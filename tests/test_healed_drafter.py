"""Unit, causality, quantization, and CudaEngineRunner tests for HealedDrafterRecipe."""

from __future__ import annotations

from pathlib import Path

import torch

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import RunConfig
from myron.recipes.healed_drafter import (
    HealedDrafterBatch,
    HealedDrafterRecipe,
    HealedRealOpenMTP,
    RealDrafterSpec,
    causally_align_trunk_to_native,
    compute_healed_drafter_loss,
    pack_int4_group64,
    pack_int8_per_row,
    select_passage_anchors,
    unpack_int4_group64,
)


def _tiny_drafter_spec(kind: str = "dflash2") -> RealDrafterSpec:
    return RealDrafterSpec(
        tag=f"tiny_{kind}",
        writer="glm-5.3" if kind == "dflash2" else "kimi-k3",
        kind=kind,
        tokenizer_tag="tiny_tok",
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        rms_eps=1e-5,
        rope_theta=10000.0,
        codebook_rank=32,
        conv_kernel_size=2,
        conv_group_size=16,
    )


def test_int4_group64_and_int8_roundtrip_accuracy() -> None:
    torch.manual_seed(3)
    w = torch.randn((32, 128), dtype=torch.float32) * 0.25
    q4, s4 = pack_int4_group64(w)
    assert q4.shape == (32, 64) and q4.dtype == torch.uint8
    w_hat = unpack_int4_group64(q4, s4, torch.float32)
    rel_err = (w - w_hat).norm() / w.norm()
    assert float(rel_err) < 0.16

    table = torch.randn((96, 32), dtype=torch.float32) * 0.5
    q8, s8 = pack_int8_per_row(table)
    t_hat = q8.float() * s8.float().unsqueeze(-1)
    assert float((table - t_hat).norm() / table.norm()) < 0.015


def test_healed_drafter_strict_causality_and_runner(tmp_path: Path) -> None:
    torch.manual_seed(17)

    def build_state(_cfg: RunConfig) -> TorchTrainState:
        spec = _tiny_drafter_spec("dflash2")
        m = HealedRealOpenMTP(
            spec=spec,
            trunk_hidden_size=32,
            n_trunk_depths=3,
            horizons=4,
            lora_rank=8,
            bridge_bottleneck=32,
            vocab_tile_tokens=32,
        )
        # Initialize quantized buffers with non-zero weights so attention/conv/codebooks are active
        for mod in m.modules():
            if hasattr(mod, "pack_from_float") and hasattr(mod, "in_features"):
                mod.pack_from_float(torch.randn((mod.out_features, mod.in_features)) * 0.05)
        m.prev_table.pack_from_float(torch.randn((spec.vocab_size, spec.codebook_rank)) * 0.2)
        m.next_table.pack_from_float(torch.randn((spec.vocab_size, spec.codebook_rank)) * 0.2)
        return TorchTrainState(model=m)

    fixed_batch = HealedDrafterBatch(
        aligned_trunk_ctx=torch.randn((4, 14, 96), dtype=torch.float32),
        aligned_trunk_emb=torch.randn((4, 14, 32), dtype=torch.float32),
        native_ids=torch.randint(1, 90, (4, 14), dtype=torch.long),
        native_valid=torch.ones((4, 14), dtype=torch.bool),
        anchor_pos=torch.tensor([[1, 4, 7], [1, 5, 8], [2, 5, 8], [0, 3, 6]], dtype=torch.long),
        anchor_valid=torch.ones((4, 3), dtype=torch.bool),
        is_target_writer=torch.tensor([True, True, False, False]),
        anchor_weights=torch.tensor([[2.25, 1.0, 1.0]] * 4, dtype=torch.float32),
    )

    def build_data(_cfg: RunConfig):
        def stream():
            while True:
                yield fixed_batch

        return stream(), {"val_drafter": [fixed_batch]}

    recipe = HealedDrafterRecipe(state_builder=build_state, data_builder=build_data)

    # Verify parity gate directly (checks zero causal future leakage!)
    st = build_state(RunConfig(run_dir=tmp_path / "p"))
    rep = recipe.parity_gate(st)
    assert rep.passed, rep.detail

    loss, metrics = compute_healed_drafter_loss(st.model, fixed_batch)  # type: ignore[arg-type]
    assert torch.isfinite(loss)
    loss.backward()
    assert metrics["pos_nll"] > 0.0

    cfg = RunConfig(
        run_dir=tmp_path / "run_healed",
        total_steps=6,
        warmup_steps=1,
        lr=1e-2,
        eval_every=3,
        ckpt_every=6,
        primary_metric="val_drafter",
        higher_is_better=True,
    )
    receipt = CudaEngineRunner(cfg).run(recipe)
    assert receipt.completed_steps == 6
    assert receipt.best_primary is not None and receipt.best_primary >= 0.5


def test_causal_byte_alignment_and_anchor_selection() -> None:
    class _CharTok:
        def __init__(self, step: int) -> None:
            self.step = step
            self.chunks: list[str] = []

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            self.chunks = [text[i : i + self.step] for i in range(0, len(text), self.step)]
            return list(range(len(self.chunks)))

        def decode(self, ids: list[int], clean_up_tokenization_spaces: bool = False) -> str:
            return "".join(self.chunks[i] for i in ids)

    t_tok = _CharTok(step=4)
    n_tok = _CharTok(step=3)
    txt = "First short sentence. Second sentence follows cleanly!"
    t_ids, n_ids, n_map, s_flags = causally_align_trunk_to_native(txt, t_tok, n_tok)
    assert len(n_ids) == len(n_map) == len(s_flags)
    # Every mapped trunk token index must be non-decreasing and within bounds
    assert all(0 <= m < len(t_ids) for m in n_map)
    assert n_map == sorted(n_map)
    assert any(f == 1 for f in s_flags)
    anc = select_passage_anchors(len(n_ids), s_flags, max_anchors=6, horizons=4)
    assert len(anc) <= 6 and all(0 <= a < len(n_ids) - 4 for a in anc)
