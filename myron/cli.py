"""Command-line interface and 1-call turnkey API (`myron` / `torchrun -m myron.cli`)."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import shlex
import sys
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import torch

from myron.contracts.data_governance import (
    EPHEMERAL_DISTILL_MARKER,
    assert_trainable_input,
    clean_workspace_storage,
    ephemeral_payload_sha256,
    inspect_asset_content,
    mark_asset,
    mark_distill_consumed,
    restore_sealed_asset,
    seal_asset,
    verify_asset,
    why_not_ephemeral,
)
from myron.contracts.jsonl_audit import _items, run_leak_audit, whole_texts
from myron.contracts.leak_guard import normalize_text
from myron.contracts.library_bridge import sha256_file, training_blocked
from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import RunConfig, StageReceipt

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
# Thai, Lao, Burmese, Khmer, kana and Han: no spaces, so a whole sentence is one word to the audit.
_UNSPACED_RE = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\U00020000-\U0003ffff]"
)


def _eval_prompts(eval_jsonl: str | Path, audit_field: str | None) -> tuple[set[str], set[str]]:
    """The normalized prompts of an eval file: those long enough to recognize inside other text, and the others.

    Under four words a match inside other text is chance. Two characters without spaces count as one word.
    """
    long: set[str] = set()
    short: set[str] = set()
    evidence, prompts, _ = whole_texts(list(_items(Path(eval_jsonl), audit_field)), audit_field)
    for prompt in evidence | prompts:
        words = sum(len(_UNSPACED_RE.findall(word)) / 2 or 1 for word in prompt.split())
        (long if words >= 4 else short).add(prompt)
    return long, short


def _shares_eval_text(texts: Sequence[str], eval_jsonl: str | Path, shingle_k: int, audit_field: str | None) -> bool:
    """Whether running text (a corpus, decoded tokens) holds an eval row, which an audit of dataset rows would find."""
    with tempfile.TemporaryDirectory() as tmp:
        rows = Path(tmp) / "text.jsonl"
        rows.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")
        audit = run_leak_audit(
            [rows], [eval_jsonl], shingle_k=shingle_k, audit_field=audit_field, running_text=True
        )
        if not audit.passed:
            return True
    # The audit cannot tell where a prompt starts in running text, so it misses prompts shorter than a shingle.
    held = "\n".join(f" {normalize_text(text)} " for text in texts)
    long, _ = _eval_prompts(eval_jsonl, audit_field)
    return any((p if _UNSPACED_RE.search(p) else f" {p} ") in held for p in long)


def _user_turns(tok: Any, texts: Sequence[str]) -> set[str] | None:
    """The normalized user turns of decoded training rows, or None when the chat template does not mark them."""
    from myron.data import _encode_raw_text, _render_chat_text

    first, reply, second, rule = "FIRSTQUESTION", "FIRSTREPLY", "SECONDQUESTION", "SYSTEMPROMPT"
    chat = [{"role": "user", "content": first}, {"role": "assistant", "content": reply}, {"role": "user", "content": second}]
    plain = _render_chat_text(tok, chat, add_generation_prompt=True)
    ruled = _render_chat_text(tok, [{"role": "system", "content": rule}, *chat], add_generation_prompt=True)
    # What stands before every user turn, compared from the end, and what stands after every one.
    before = [text.partition(turn)[0][::-1] for text, turn in ((plain, first), (plain, second), (ruled, first))]
    head = os.path.commonprefix(before)
    if not head.strip():  # This template writes the system prompt into the first user turn.
        head = os.path.commonprefix(before[:2])
    foot = os.path.commonprefix([plain.partition(turn)[2] for turn in (first, second)])
    end = _encode_raw_text(tok, foot)[:1]
    if not tok.decode(end, skip_special_tokens=True):
        foot = tok.decode(end, skip_special_tokens=False)
    # Decoding can change the white space next to a special token.
    head, foot = (r"\s*".join(map(re.escape, mark.split())) for mark in (head[::-1], foot))
    if not (head and foot):
        return None
    frame = re.compile(rf"{head}(.*?)(?={foot})", re.DOTALL)

    def turns(text: str) -> list[str]:
        return [turn.strip() for turn in frame.findall(text)]

    def last_paragraphs(text: str) -> list[str]:
        return [turn.rpartition("\n\n")[2] for turn in turns(text)]

    plain, ruled = (tok.decode(_encode_raw_text(tok, text), skip_special_tokens=False) for text in (plain, ruled))
    # Nothing separates a system prompt inside a user turn from the question but the blank line between them.
    readers = [turns] if turns(ruled) == [first, second] else [turns, last_paragraphs]
    if turns(plain) != [first, second] or readers[-1](ruled) != [first, second]:
        return None
    return {normalize_text(turn) for text in texts for read in readers for turn in read(text)}


def _audit_shards(
    tok: Any,
    batches: Sequence[Any],
    shard_dir: Path,
    eval_jsonl: str | Path,
    shingle_k: int,
    audit_field: str | None,
    *,
    source_known: bool,
    rows_audited: bool,
) -> str:
    """Audit the token ids of Top-K shards against an eval file. Returns a note on what the ids cannot show, or "".

    `source_known`: the shard manifest has the digest of the JSONL they were captured from. `rows_audited`: the rows of
    a JSONL that this digest does not confirm were already audited.
    """
    if source_known:
        way_out = "Pass the JSONL they were captured from as train_jsonl to audit its rows instead"
    else:
        # Marking again without the flag would drop the marker.
        flag = " --ephemeral-distill" if (shard_dir / EPHEMERAL_DISTILL_MARKER).exists() else ""
        way_out = (
            "Their manifest does not name the JSONL they were captured from. To audit its rows instead, record it with "
            f"`myron data mark {shlex.quote(str(shard_dir))} --id ID --kind datasets{flag} --source-dataset JSONL` "
            "and pass the same JSONL as train_jsonl"
        )
    if not hasattr(tok, "decode"):
        return f"the shards in {shard_dir} hold token ids, and the tokenizer has no decode. Not compared with eval_jsonl. {way_out}"
    texts = [tok.decode(ids, skip_special_tokens=False) for batch in batches for ids in batch.input_ids.tolist()]
    _, short = _eval_prompts(eval_jsonl, audit_field)
    turns = _user_turns(tok, texts) if short else set()
    if _shares_eval_text(texts, eval_jsonl, shingle_k, audit_field) or (turns and not short.isdisjoint(turns)):
        raise RuntimeError(
            f"LeakageGuard blocked training: the Top-K shards in {shard_dir} share text with eval_jsonl. {way_out}"
        )
    rows = list(_items(Path(eval_jsonl), audit_field))
    unread = {
        "ids or groups": sum(bool(row.group) for row in rows),
        "hex fields": sum(bool(row.raw_hex) for row in rows),
        "prompts under four words": len(short) if turns is None else 0,
    }
    listed = ", ".join(f"{what} ({count})" for what, count in unread.items() if count)
    if not listed:
        return ""
    compared = "Compared with eval_jsonl through train_jsonl alone" if rows_audited else "Not compared with eval_jsonl"
    return f"the shards in {shard_dir} hold token ids only. {compared}: {listed}. {way_out}"


# train_causal_lm options that do not change what is trained, so a resumed run may change them.
_NOT_TRAINING = frozenset(
    {
        "out_dir", "total_steps", "chunk_size", "gradient_checkpointing", "ckpt_every", "export_peft_dir",
        "wise_ft_attn_alpha", "wise_ft_mlp_alpha", "mark_shards_used", "clean_used_shards", "audit_shingle_k",
        "audit_field",
        # The runner compares the subspace guard itself.
        "subspace_text", "subspace_energy",
    }
)
# Inputs count by content, not by where they were read from.
_INPUTS = frozenset({"model_or_id", "tokenizer", "train_jsonl", "shard_dir", "eval_jsonl"})


def _trunk_tokens(batch: Any) -> int:
    """Token positions that a micro-batch sends through the trunk, padding included."""
    ids = (value for name, value in vars(batch).items() if name.endswith("_ids"))
    return sum(t.numel() for t in ids if t.ndim == 2)


@contextlib.contextmanager
def _fitted_checkpointing(wrapped: Any, recipe: Any, cfg: RunConfig, dctx: Any) -> Iterator[None]:
    """Train with activation checkpointing only on the decoder layers that the widest micro-batch has no memory for.

    The run stays within the memory that is available now, so it does not press other users of the same memory. Should
    a step run out of it, the runner checkpoints every layer from then on, without that limit, and repeats the step.
    """
    from myron.backends.torch_cuda.memory import available_share, memory_limit
    from myron.hf import checkpoint_every_layer, fit_activation_checkpointing

    layers = wrapped.checkpointed_layers
    widest = max(recipe.train_batches, key=_trunk_tokens, default=None)
    if dctx.device.type != "cuda" or not layers or widest is None:
        yield
        return

    def widest_step() -> None:
        loss, _ = recipe.forward_and_loss(recipe.build_state(cfg), widest)
        loss.backward()

    count = wrapped.checkpointed_layers = fit_activation_checkpointing(wrapped.model, widest_step, dctx.device)
    if dctx.is_main:
        print(
            f"[train] activation checkpointing on {count} of {layers} layers: free GPU memory holds the activations "
            f"of {'all' if not count else layers - count} for the widest micro-batch ({_trunk_tokens(widest):,} tokens)"
            + (". Out-of-memory messages above this line come from trying more" if count else ""),
            file=sys.stderr,
        )
    with contextlib.ExitStack() as limit:
        if count < layers:
            index = torch.cuda.current_device() if dctx.device.index is None else dctx.device.index
            limit.enter_context(memory_limit(available_share(index), index))

        def on_out_of_memory() -> bool:
            limit.close()
            changed = checkpoint_every_layer(wrapped.model)
            if changed:
                wrapped.checkpointed_layers = layers
                print(f"[train] out of GPU memory: checkpointing all {layers} layers from here on", file=sys.stderr)
            return changed

        recipe.on_out_of_memory = on_out_of_memory
        yield


def _batches_sha256(streams: Mapping[str, Iterable[Any]]) -> str:
    """Digest of named batch streams with every field: token ids, labels, weights and teacher tensors."""
    digest = hashlib.sha256()
    for name, batches in streams.items():
        digest.update(f"{name}\n".encode())
        for batch in batches:
            for field in dataclasses.fields(batch):
                value = getattr(batch, field.name)
                if isinstance(value, torch.Tensor):
                    digest.update(f"{field.name} {value.dtype} {tuple(value.shape)}\n".encode())
                    digest.update(value.cpu().contiguous().numpy().tobytes())
                else:
                    digest.update(f"{field.name} {value!r}\n".encode())
    return digest.hexdigest()


def _base_sha256(model: torch.nn.Module) -> str:
    """Digest of the frozen weights under the names they had before LoRA wrapped them."""
    from myron.adapters.lora import LoRALinear
    from myron.backends.torch_cuda.partial_resume import _blocks, _hash_workers

    adapted = {name for name, mod in model.named_modules() if isinstance(mod, LoRALinear)}

    def record(item: tuple[str, torch.nn.Parameter]) -> list[Any]:
        name, weight = item
        owner, _, leaf = name.rpartition(".base.")
        digest = hashlib.sha256()
        for block in _blocks(weight):
            digest.update(block.cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        return [f"{owner}.{leaf}" if owner in adapted else name, str(weight.dtype), list(weight.shape), digest.hexdigest()]

    frozen = [(name, p) for name, p in model.named_parameters() if not p.requires_grad]
    with ThreadPoolExecutor(_hash_workers()) as pool:
        records = sorted(pool.map(record, frozen))
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def _write_json(path: Path, doc: Mapping[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _claim_run_dir(run_dir: Path, settings: Mapping[str, Any], total_steps: int) -> tuple[int, dict[str, Any]]:
    """Bind a run directory to one run. Returns the step it continues from and what run_identity.json records.

    The runner resumes any checkpoint in the directory. One that another run wrote would be trained on, or only
    exported again, under this run's name.
    """
    checkpoint = run_dir / "ckpt" / "latest" / "trainer_state.pt"
    path = run_dir / "run_identity.json"
    settings = json.loads(json.dumps(settings, default=str))
    step, changes = 0, []
    if checkpoint.exists():
        way_out = f"Use a new --out-dir, or delete {run_dir} to start over"
        if not path.exists():
            raise ValueError(
                f"{checkpoint} has no {path.name}, so nothing says which data and settings it was trained with. {way_out}"
            )
        saved = json.loads(path.read_text(encoding="utf-8"))
        old = saved["settings"]
        differs = [k for k in sorted(old.keys() | settings.keys()) if old.get(k) != settings.get(k)]
        if differs:
            width = {k: 12 if k.endswith("_sha256") else None for k in differs}
            shown = ", ".join(f"{k} {str(old.get(k))[:width[k]]} -> {str(settings.get(k))[:width[k]]}" for k in differs)
            raise ValueError(f"{run_dir} holds the checkpoint of a run with other inputs or settings: {shown}. {way_out}")
        step = int(torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)["step"])
        if step > total_steps:
            raise ValueError(f"{checkpoint} is at step {step}, past total_steps={total_steps}. {way_out}")
        # Steps up to here followed the earlier schedule. A second change at the same step replaces the first.
        changes, before = saved["total_steps_changes"], saved["total_steps"]
        if changes and changes[-1]["at_step"] == step:
            before = changes.pop()["from"]
        if before != total_steps:
            changes.append({"at_step": step, "from": before, "to": total_steps})
        done = " (nothing left to train, exporting again)" if step == total_steps else ""
        print(f"[train] {run_dir}: resuming at step {step} of {total_steps}{done}", file=sys.stderr)
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {"settings": settings, "total_steps": total_steps, "total_steps_changes": changes}
    _write_json(path, record)
    return step, record


def _count_rows(rows: str | Path | Sequence[Any]) -> int:
    from myron.data import load_jsonl_rows

    return len(load_jsonl_rows(rows)) if isinstance(rows, (str, Path)) else len(rows)


def _dropped_eval_rows(
    eval_jsonl: str | Path | Sequence[Mapping[str, Any]], slices: Mapping[str, Sequence[Any]], max_length: int
) -> dict[str, int]:
    """Rows per slice that gave nothing to score. A slice that lost every row would leave the gate unnoticed."""
    from myron.data import load_jsonl_rows

    names = [str(row.get("slice") or "default") for row in load_jsonl_rows(eval_jsonl)]
    rows = Counter("val" if name == "default" else name for name in names)
    scored = {name: sum(len(b.input_ids) for b in batches) for name, batches in slices.items()}
    lost = sorted(rows.keys() - scored.keys())
    if not rows:
        raise ValueError("eval_jsonl has no rows, so the gate would have nothing to score")
    if lost:
        raise ValueError(
            f"eval_jsonl has no row to score in {', '.join(lost)}, so the gate would not cover it. A row is skipped when it "
            f"has no assistant turn that starts within max_length={max_length} tokens, or when the chat template cannot "
            "render it: the warning before this says which it is. Raise max_length, or fix or remove these rows"
        )
    return {name: n - scored[name] for name, n in sorted(rows.items()) if n > scored[name]}


def _record_sha256(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _finished_receipt(run_dir: Path, receipt: StageReceipt, record: Mapping[str, Any]) -> tuple[StageReceipt, int]:
    """The receipt of a run that was already complete, and the step its last session started from.

    A call that had nothing left to train measured neither a loss nor a training time.
    """
    path = run_dir / "stage_receipt.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        # An earlier run in this directory leaves its receipt until the next export.
        if saved.get("run_identity_sha256") == _record_sha256(record):
            fields = {f.name: saved[f.name] for f in dataclasses.fields(StageReceipt)}
            return StageReceipt(**fields), saved["resumed_from_step"]
    # That session ended before it could export. Its last loss is in the step log.
    loss = float("nan")
    for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:  # cut off by a kill
            continue
        if row.get("event") == "step" and row["step"] == receipt.completed_steps:
            loss = row["loss"]
    return dataclasses.replace(receipt, final_loss=loss), receipt.completed_steps


def train_causal_lm(
    model_or_id: str | Path | torch.nn.Module,
    *,
    out_dir: str | Path,
    mode: str = "sft",
    train_jsonl: str | Path | Sequence[Mapping[str, Any]] | None = None,
    shard_dir: str | Path | None = None,
    eval_jsonl: str | Path | Sequence[Mapping[str, Any]] | None = None,
    tokenizer: Any | None = None,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_targets: Sequence[str] | str = "all-linear",
    use_rslora: bool = False,
    use_dora: bool = False,
    total_steps: int = 200,
    lr: float = 1.5e-4,
    warmup_steps: int | None = None,
    weight_decay: float = 0.01,
    batch_size: int = 4,
    grad_accum: int = 2,
    max_length: int = 2048,
    chunk_size: int = 512,
    payload_weight: float = 1.0,
    alpha_kl: float = 0.5,
    target_think_alpha: float | None = None,
    target_payload_alpha: float | None = None,
    replay_alpha: float | None = None,
    use_ref_dpo: bool = False,
    pref_beta: float | None = None,
    pref_anchor_weight: float | None = None,
    ema_decay: float = 0.90,
    eval_every: int | None = None,
    ckpt_every: int | None = None,
    primary_metric: str = "primary",
    large_slice_tol: float = -0.015,
    small_slice_tol: float = -0.025,
    eval_cot_stub: bool = False,
    export_peft_dir: str | Path | None = None,
    wise_ft_attn_alpha: float | None = None,
    wise_ft_mlp_alpha: float | None = None,
    mark_shards_used: bool = True,
    clean_used_shards: bool = False,
    audit_shingle_k: int = 12,
    audit_field: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool | float | str = "auto",
    subspace_text: str | Path | None = None,
    subspace_energy: float | None = None,
    seed: int = 42,
) -> tuple[StageReceipt, Path | None]:
    """One-call turnkey training & distillation pipeline for any HuggingFace CausalLM (1 GPU or `torchrun` multi-GPU).

    `out_dir` belongs to one run. The same call resumes its last checkpoint, also with more `total_steps`. Other data,
    base weights or training settings raise ValueError when there is a checkpoint; `run_identity.json` records them.
    `seed` fixes the initial adapter, the batch order and every draw during training.

    `gradient_checkpointing="auto"` tries the widest micro-batch before the first step and checkpoints only the decoder
    layers whose activations do not fit in the GPU memory that is free then. True checkpoints every layer, for the
    lowest memory use, and a fraction that share of them. Without checkpointing, PyTorch's allocator can hold twice
    the memory that the run needs. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True prevents that; `myron train` sets it.
    """
    options = dict(locals())
    if isinstance(gradient_checkpointing, str) and gradient_checkpointing != "auto":
        raise ValueError(f"gradient_checkpointing must be 'auto', a bool or a fraction, got {gradient_checkpointing!r}")
    from myron.adapters.subspace import (
        DEFAULT_ENERGY,
        attach_subspace_guard,
        read_general_text,
    )
    from myron.backends.torch_cuda.dist import DistContext
    from myron.backends.torch_cuda.runner import CudaEngineRunner
    from myron.data import (
        build_eval_slices,
        build_preference_batches,
        build_sft_batches,
        load_offline_topk_batches,
    )
    from myron.hf import merge_peft_wise_ft, wrap_hf_causal_lm
    from myron.recipes.distill_offline import OfflineTopKDistillRecipe
    from myron.recipes.sft_pref import SftPreferenceRecipe

    run_path = Path(out_dir)
    if isinstance(train_jsonl, (str, Path)):
        try:
            assert_trainable_input(Path(train_jsonl))
        except (PermissionError, ValueError) as exc:
            raise RuntimeError(f"Pre-flight LeakageGuard blocked training: {exc}") from exc
    if shard_dir is not None:
        try:
            assert_trainable_input(Path(shard_dir))
        except (PermissionError, ValueError) as exc:
            raise RuntimeError(f"Pre-flight LeakageGuard blocked training: {exc}") from exc
        if clean_used_shards and (reason := why_not_ephemeral(shard_dir)):
            raise ValueError(f"clean_used_shards cannot purge '{shard_dir}': {reason}. Without the option the shards stay")
    if eval_jsonl is not None and train_jsonl is not None and isinstance(train_jsonl, (str, Path)) and isinstance(eval_jsonl, (str, Path)):
        audit = run_leak_audit(
            [train_jsonl],
            [eval_jsonl],
            shingle_k=int(audit_shingle_k),
            audit_field=(audit_field or None),
        )
        if not audit.passed:
            raise RuntimeError(
                f"Pre-flight LeakageGuard blocked training: exact_hits={audit.exact_text_hits}, "
                f"shingle_hits={audit.shingle_hits}, group_overlap={audit.train_val_group_overlap}, "
                f"unauditable_rows={audit.unauditable_rows} (unread fields: {', '.join(audit.unread_fields) or 'none'}). "
                "If the rows only share the text around their questions, name the column that tells the questions apart "
                "with audit_field (--audit-field)"
            )

    if subspace_text is None:
        if subspace_energy is not None:
            raise ValueError("subspace_energy does nothing without subspace_text")
    elif training_blocked(Path(subspace_text)):
        raise PermissionError(f"subspace_text is a protected or held-out asset: {subspace_text}")

    dctx = DistContext.detect_and_init()
    try:
        # The runner seeds after the adapters exist, too late for their initial weights.
        torch.manual_seed(seed)
        wrapped = wrap_hf_causal_lm(
            model_or_id,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_targets=lora_targets,
            use_rslora=use_rslora,
            use_dora=use_dora,
            dtype=dtype,
            device=dctx.device,
            gradient_checkpointing=True if gradient_checkpointing == "auto" else gradient_checkpointing,
            load_tokenizer=(tokenizer is None and isinstance(model_or_id, (str, Path))),
        )
        tok = tokenizer if tokenizer is not None else wrapped.tokenizer
        if tok is None:
            raise ValueError("tokenizer is required when passing an in-memory nn.Module to train_causal_lm")

        subspace: dict[str, Any] | None = None
        if subspace_text is not None:
            chunks, general_text = read_general_text(tok, subspace_text)
            # The guard protects what the model does on this text, so eval rows inside it would score as kept.
            if isinstance(eval_jsonl, (str, Path)) and _shares_eval_text(
                [general_text], eval_jsonl, int(audit_shingle_k), audit_field or None
            ):
                raise RuntimeError("LeakageGuard blocked training: subspace_text shares text with eval_jsonl")
            guard = attach_subspace_guard(
                wrapped.model,
                chunks,
                energy=DEFAULT_ENERGY if subspace_energy is None else subspace_energy,
                forward=wrapped.backbone_fn,
            )
            subspace = guard.summary()

        ev_every = eval_every if eval_every is not None else max(10, total_steps // 2)
        eval_slices: dict[str, Any] = {}
        dropped: dict[str, Any] = {"train": 0, "eval": {}}
        # Without evals during training, a step-0 eval would make the untrained adapter the best one seen.
        if eval_jsonl is not None and ev_every > 0:
            eval_slices = build_eval_slices(
                tok,
                eval_jsonl,
                batch_size=batch_size,
                max_length=max_length,
                eval_cot_stub=eval_cot_stub,
            )
            dropped["eval"] = _dropped_eval_rows(eval_jsonl, eval_slices, max_length)

        mode_norm = mode.strip().lower()
        shards_read: str | None = None  # stays None in a mode that loads none
        if (pref_beta is not None or pref_anchor_weight is not None) and mode_norm not in ("smpo", "dpo", "pref"):
            raise ValueError(f"pref_beta / pref_anchor_weight apply to smpo/dpo only, not mode='{mode}'")
        if mode_norm == "sft":
            if train_jsonl is None:
                raise ValueError("mode='sft' requires train_jsonl")
            train_batches = build_sft_batches(
                tok,
                train_jsonl,
                batch_size=batch_size,
                max_length=max_length,
                payload_weight=payload_weight,
                world_size=dctx.world_size,
                seed=seed,
            )
            dropped["train"] = _count_rows(train_jsonl) - sum(len(b.input_ids) for b in train_batches)
            recipe: Any = SftPreferenceRecipe(
                model_builder=wrapped.as_builder(),
                train_batches=train_batches,
                eval_slices=eval_slices,
                chunk_size=chunk_size,
            )
        elif mode_norm in ("smpo", "dpo", "pref"):
            # None keeps the mode's own default (SftPreferenceRecipe decides per mode).
            pref_kwargs: dict[str, float] = {}
            if pref_beta is not None:
                pref_kwargs["beta"] = float(pref_beta)
            if pref_anchor_weight is not None:
                pref_kwargs["sft_anchor_weight"] = float(pref_anchor_weight)
            if train_jsonl is None:
                raise ValueError(f"mode='{mode}' requires train_jsonl")
            pref_batches = build_preference_batches(
                tok, train_jsonl, batch_size=max(1, batch_size // 2), max_length=max_length
            )
            dropped["train"] = _count_rows(train_jsonl) - sum(len(b.chosen_ids) for b in pref_batches)
            recipe = SftPreferenceRecipe(
                model_builder=wrapped.as_builder(),
                train_batches=pref_batches,
                eval_slices=eval_slices,
                chunk_size=chunk_size,
                use_ref_dpo=(mode_norm == "dpo" or use_ref_dpo),
                **pref_kwargs,
            )
        elif mode_norm in ("topk_kd", "kd", "distill"):
            if shard_dir is None:
                raise ValueError("mode='topk_kd' requires shard_dir (created via capture_topk_shards / `myron capture-topk`)")
            audited_sha = None
            if isinstance(train_jsonl, (str, Path)) and isinstance(eval_jsonl, (str, Path)):
                audited_sha = sha256_file(Path(train_jsonl))
            t_th = alpha_kl if target_think_alpha is None else target_think_alpha
            t_pl = alpha_kl if target_payload_alpha is None else target_payload_alpha
            r_al = alpha_kl if replay_alpha is None else replay_alpha
            shards_read = ephemeral_payload_sha256(shard_dir)
            kd_batches = load_offline_topk_batches(
                shard_dir,
                tokenizer=tok,
                payload_weight=payload_weight,
                target_think_alpha=t_th,
                target_payload_alpha=t_pl,
                replay_alpha=r_al,
                # The pre-flight audit read train_jsonl, which says nothing about shards of another file.
                expected_source_sha256=audited_sha,
            )
            manifest = json.loads((Path(shard_dir) / "shard_manifest.json").read_text(encoding="utf-8"))
            source_sha = manifest.get("source_dataset_sha256")
            # A manifest without the digest says nothing about where its shards came from.
            if isinstance(eval_jsonl, (str, Path)) and not (source_sha and source_sha == audited_sha):
                note = _audit_shards(
                    tok,
                    kd_batches,
                    Path(shard_dir),
                    eval_jsonl,
                    int(audit_shingle_k),
                    audit_field or None,
                    source_known=bool(source_sha),
                    rows_audited=audited_sha is not None,
                )
                if note and dctx.is_main:
                    print(f"[train] {note}", file=sys.stderr)
            recipe = OfflineTopKDistillRecipe(
                model_builder=wrapped.as_builder(),
                train_batches=kd_batches,
                eval_slices=eval_slices,
                alpha_kl=alpha_kl,
                chunk_size=chunk_size,
            )
        else:
            raise ValueError(f"Unsupported training mode '{mode}'. Choose from: sft, smpo, dpo, topk_kd")

        ck_every = ckpt_every if ckpt_every is not None else max(10, total_steps // 2)
        cfg = RunConfig(
            run_dir=run_path,
            total_steps=total_steps,
            lr=lr,
            warmup_steps=warmup_steps if warmup_steps is not None else max(1, total_steps // 10),
            weight_decay=weight_decay,
            grad_accum=grad_accum,
            eval_every=ev_every if eval_slices else 0,
            ckpt_every=ck_every,
            ema_decay=ema_decay,
            save_trainable_only=True,
            seed=seed,
            primary_metric=primary_metric,
            higher_is_better=True,
        )
        gate = ValDeltaGate(
            higher_is_better=True,
            large_slice_tol=large_slice_tol,
            small_slice_tol=small_slice_tol,
        )
        claim: Any = None
        if dctx.is_main:
            settings = {
                **{k: v for k, v in options.items() if k not in _NOT_TRAINING | _INPUTS},
                "lora_targets": lora_targets if isinstance(lora_targets, str) else sorted(set(lora_targets)),
                "mode": mode_norm,
                "world_size": dctx.world_size,
                "base_sha256": _base_sha256(wrapped.model),
                "train_sha256": _batches_sha256({"train": recipe.train_batches}),
                "eval_sha256": _batches_sha256(eval_slices) if eval_slices else None,
            }
            try:
                claim = _claim_run_dir(run_path, settings, total_steps)
            except ValueError as exc:
                claim = exc
        # Every rank has to stop, or the others would wait for rank 0.
        claim = dctx.broadcast_object(claim)
        if isinstance(claim, ValueError):
            raise claim
        resumed_from, record = claim
        runner = CudaEngineRunner(cfg, gate=gate)
        auto = gradient_checkpointing == "auto"
        with _fitted_checkpointing(wrapped, recipe, cfg, dctx) if auto else contextlib.nullcontext():
            receipt = runner.run(recipe)
        if resumed_from == receipt.completed_steps > 0:
            receipt, resumed_from = dctx.broadcast_object(
                _finished_receipt(run_path, receipt, record) if dctx.is_main else None
            )

        exported_peft: Path | None = None
        peft_dest = Path(export_peft_dir) if export_peft_dir is not None else (run_path / "peft_adapter")
        if dctx.is_main:
            # Load ValDeltaGate promoted `best/weights.pt` if promoted after step 0;
            # if held at step 0, prefer `best_raw/weights.pt` over arbitrary final step and record provenance.
            best_pt = run_path / "best" / "weights.pt"
            raw_pt = run_path / "best_raw" / "weights.pt"
            ckpt_source = "final_step"
            if receipt.best_step > 0 and best_pt.exists():
                best_sd = torch.load(best_pt, map_location=dctx.device, weights_only=True)
                wrapped.model.load_state_dict(best_sd, strict=False)
                ckpt_source = "val_delta_best"
            elif eval_slices and raw_pt.exists():
                raw_sd = torch.load(raw_pt, map_location=dctx.device, weights_only=True)
                wrapped.model.load_state_dict(raw_sd, strict=False)
                ckpt_source = "best_raw_val_delta_held"
            if wise_ft_attn_alpha is None and wise_ft_mlp_alpha is None:
                exported_peft = wrapped.save_peft_pretrained(peft_dest)
            else:
                a_at = 1.0 if wise_ft_attn_alpha is None else float(wise_ft_attn_alpha)
                a_ml = 1.0 if wise_ft_mlp_alpha is None else float(wise_ft_mlp_alpha)
                raw_peft = wrapped.save_peft_pretrained(run_path / "peft_adapter_raw")
                exported_peft = merge_peft_wise_ft(
                    [raw_peft], peft_dest, attn_alpha=a_at, mlp_alpha=a_ml, base=wrapped.model
                )
            _write_json(
                run_path / "stage_receipt.json",
                {
                    **dataclasses.asdict(receipt),
                    **record["settings"],
                    "total_steps": total_steps,
                    "total_steps_changes": record["total_steps_changes"],
                    "run_identity_sha256": _record_sha256(record),
                    # elapsed_seconds covers the steps after this one.
                    "resumed_from_step": resumed_from,
                    "warmup_steps": cfg.warmup_steps,
                    "eval_every": cfg.eval_every,
                    "ckpt_every": cfg.ckpt_every,
                    "dropped_rows": dropped,
                    "base_model": wrapped.base_model_id,
                    "trainable_params": wrapped.trainable_params,
                    "split_parity_max_err": wrapped.split_parity_max_err,
                    "hub_kernels": wrapped.hub_kernels,
                    "checkpointed_layers": wrapped.checkpointed_layers,
                    "lora_subspace_guard": subspace,
                    "exported_checkpoint_source": ckpt_source,
                    "peft_adapter_dir": str(exported_peft),
                },
            )
            consumed: dict[str, Any] = {}
            if shards_read and (mark_shards_used or clean_used_shards):
                consumed = mark_distill_consumed(
                    shard_dir,
                    run_id=run_path.name,
                    metrics_summary={"best_step": receipt.best_step, "best_primary": receipt.best_primary},
                    payload_sha256=shards_read,
                )
            if clean_used_shards and shard_dir is not None and not (
                consumed and clean_workspace_storage([shard_dir], clean_consumed_distill=True, dry_run=False).cleaned
            ):
                why = f"mode='{mode}' does not read shards" if shards_read is None else "they changed after this run loaded them"
                warnings.warn(f"clean_used_shards left the shards in '{shard_dir}': {why}", stacklevel=2)
        dctx.barrier()
        return receipt, peft_dest
    finally:
        dctx.cleanup()


def _cmd_audit_leak(args: argparse.Namespace) -> int:
    try:
        rec = run_leak_audit(
            args.train_jsonl, args.eval_jsonl,
            shingle_k=args.shingle_k, audit_field=(args.audit_field or None),
        )
    except (OSError, ValueError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}))
        return 2
    out = dataclasses.asdict(rec)
    print(json.dumps(out, indent=2))
    return 0 if rec.passed else 2


def _cmd_capture_topk(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    from myron.data import capture_topk_shards

    tok_id = args.tokenizer or args.teacher
    tok = AutoTokenizer.from_pretrained(tok_id)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    dt = torch.float32 if args.dtype == "fp32" else (torch.float16 if args.dtype == "fp16" else torch.bfloat16)
    rec = capture_topk_shards(
        args.teacher,
        tok,
        args.train_jsonl,
        args.shard_dir,
        top_k=args.top_k,
        batch_size=args.batch_size,
        max_length=args.max_length,
        world_size=args.world_size,
        dtype=dt,
    )
    out = {**dataclasses.asdict(rec), "shard_dir": str(rec.shard_dir)}
    print(json.dumps(out, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    # Micro-batches differ in width. By default PyTorch keeps separate blocks for each width and can fill the card with
    # them. It reads this variable at the first CUDA allocation. The user's own setting stays, under either name.
    if not {"PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"} & os.environ.keys():
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Up to 2.8 the only name it reads.
    dt = torch.float32 if args.dtype == "fp32" else (torch.float16 if args.dtype == "fp16" else torch.bfloat16)
    targets: Sequence[str] | str = (
        "all-linear"
        if args.lora_targets.strip() == "all-linear"
        else tuple(x.strip() for x in args.lora_targets.split(",") if x.strip())
    )
    rec, peft_dir = train_causal_lm(
        args.model,
        out_dir=args.out_dir,
        mode=args.mode,
        train_jsonl=args.train_jsonl,
        shard_dir=args.shard_dir,
        eval_jsonl=args.eval_jsonl,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_targets=targets,
        use_rslora=args.use_rslora,
        use_dora=args.use_dora,
        total_steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        chunk_size=args.chunk_size,
        payload_weight=args.payload_weight,
        alpha_kl=args.alpha_kl,
        target_think_alpha=args.target_think_alpha,
        target_payload_alpha=args.target_payload_alpha,
        replay_alpha=args.replay_alpha,
        pref_beta=args.pref_beta,
        pref_anchor_weight=args.pref_anchor_weight,
        ema_decay=args.ema_decay,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        primary_metric=args.primary_metric,
        large_slice_tol=args.large_slice_tol,
        small_slice_tol=args.small_slice_tol,
        eval_cot_stub=args.eval_cot_stub,
        export_peft_dir=args.export_peft,
        wise_ft_attn_alpha=args.wise_ft_attn,
        wise_ft_mlp_alpha=args.wise_ft_mlp,
        mark_shards_used=not args.keep_shards_unmarked,
        clean_used_shards=args.clean_used_shards,
        audit_shingle_k=args.audit_shingle_k,
        audit_field=(args.audit_field or None),
        dtype=dt,
        gradient_checkpointing=(0.0 if args.no_grad_ckpt else args.grad_ckpt_fraction),
        subspace_text=args.subspace_text,
        subspace_energy=args.subspace_energy,
        seed=args.seed,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            json.dumps(
                {
                    **dataclasses.asdict(rec),
                    "peft_adapter_dir": str(peft_dir),
                },
                indent=2,
            )
        )
    return 0


def _cmd_wise_ft(args: argparse.Namespace) -> int:
    from myron.hf import merge_peft_wise_ft

    dest = merge_peft_wise_ft(
        args.adapters,
        args.out_dir,
        attn_alpha=args.attn_alpha,
        mlp_alpha=args.mlp_alpha,
        anchor_dir=(args.anchor_adapter or None),
        base=(args.base or None),
    )
    print(
        json.dumps(
            {
                "merged_peft_dir": str(dest),
                "anchor_adapter": args.anchor_adapter or None,
                "attn_alpha": args.attn_alpha,
                "mlp_alpha": args.mlp_alpha,
            },
            indent=2,
        )
    )
    return 0


def _cmd_harvest(args: argparse.Namespace) -> int:
    from myron.data import load_jsonl_rows
    from myron.harvester import (
        HarvestItemSpec,
        HarvestPolicyConfig,
        OpenAICompatibleHarvestClient,
        QwenSubscriptionTokenProvider,
        TokenBucketGovernor,
        VerifiedDistillHarvester,
    )

    if args.qwen_subscription:
        provider = QwenSubscriptionTokenProvider()
        base_url = args.base_url or "https://api.qwen.ai/compatible-mode/v1"
        api_key: Any = provider.get_token
    else:
        base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        key_val = os.environ.get(args.api_key_env, "")
        if not key_val:
            raise RuntimeError(f"Environment variable {args.api_key_env} is empty")
        api_key = key_val

    models = [m.strip() for m in args.model.split(",") if m.strip()]
    gov = TokenBucketGovernor(rpm_limit=args.rpm_limit, tpm_limit=args.tpm_limit)
    client = OpenAICompatibleHarvestClient(base_url=base_url, api_key=api_key, model=models, governor=gov)

    rows = load_jsonl_rows(args.input_jsonl)
    specs = [
        HarvestItemSpec(
            task_id=str(r.get("id") or r.get("task_id") or f"item_{i:05d}"),
            task_type=str(r.get("task_type") or "general"),
            system_prompt=str(r.get("system") or args.system_prompt),
            user_prompt=str(r["prompt"]),
            meta=r,
        )
        for i, r in enumerate(rows)
    ]

    def _verifier(spec: HarvestItemSpec, resp: str) -> tuple[bool, Mapping[str, Any]]:
        if not resp.strip():
            return False, {"reason": "empty"}
        if args.boxed_exact and "answer" in spec.meta:
            tail = resp.split("</think>")[-1]
            boxes = _BOXED_RE.findall(tail)
            if not boxes:
                return False, {"reason": "missing_boxed"}
            got = boxes[-1].strip().lower().replace(",", "").replace(" ", "")
            exp = str(spec.meta["answer"]).strip().lower().replace(",", "").replace(" ", "")
            return (got == exp), {"got": got, "expected": exp}
        return True, {"reason": "non_empty"}

    def _diag(spec: HarvestItemSpec, _resp: str, info: Mapping[str, Any]) -> str:
        return f"Verification failed ({info.get('reason', 'mismatch')}). Re-verify step by step and emit the exact required format."

    comp_models = tuple(m.strip() for m in args.compaction_models.split(",") if m.strip())
    if comp_models and args.cot_max_words <= 0:
        print("[harvest] --compaction-models does nothing without --cot-max-words: every trace stays as written", file=sys.stderr)
    if args.max_turns < 1:
        raise ValueError(f"--max-turns must be >= 1, got {args.max_turns}")
    # One verification turn per ladder entry: greedy first, then 0.25 hotter per retry (capped at 1.0).
    ladder = tuple(min(1.0, 0.25 * i) for i in range(args.max_turns))
    policy = HarvestPolicyConfig(
        max_concurrency=args.concurrency,
        temperature_ladder=ladder,
        thinking_budget_tokens=args.thinking_budget,
        max_solve_tokens=args.max_solve_tokens,
        cot_max_words=args.cot_max_words,
        max_stream_seconds=args.max_stream_seconds,
        compaction_models=comp_models,
        live_status_path=Path(args.status_file) if args.status_file else None,
        control_path=Path(args.control_file) if args.control_file else None,
    )
    harvester = VerifiedDistillHarvester(client=client, verifier_fn=_verifier, diagnostic_fn=_diag, policy=policy)
    out_p = Path(args.output_jsonl)
    traces, rec = harvester.harvest(specs, cache_jsonl=out_p.with_suffix(".cache.jsonl"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8", errors="backslashreplace") as f:  # half an emoji has no UTF-8, only a JSON escape
        for tr in traces:
            if tr.verified:
                f.write(
                    json.dumps(
                        {
                            "id": tr.task_id,
                            "task_type": tr.task_type,
                            "prompt": tr.prompt,
                            "response": tr.response,
                            "teacher_model": tr.teacher_model,
                            "provenance": tr.provenance,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    rec_json = json.dumps(dataclasses.asdict(rec), indent=2)
    out_p.with_suffix(".receipt.json").write_text(rec_json + "\n", encoding="utf-8")
    print(rec_json)

    def _unsolved_attempts(kind: str) -> list[list[tuple[str, int | None]]]:
        """Attempts of one kind with their thinking budget, per item without an admitted trace.

        Admitted traces may come from a run with other limits.
        """
        found = [
            [(a, budget) for a, budget in zip(tr.failed_attempts, tr.thinking_budgets) if re.match(rf"turn_\d+_{kind}:", a)]
            for tr in traces
            if not tr.verified
        ]
        return [attempts for attempts in found if attempts]

    def _report_cutoffs(cut: list[list[tuple[str, int | None]]], limit: str, way_out: str) -> None:
        print(
            f"[harvest] {sum(map(len, cut))} teacher call(s) on {len(cut)} item(s) stopped at {limit} and were "
            f"rejected; {way_out}",
            file=sys.stderr,
        )

    if cut := _unsolved_attempts("length_cutoff"):
        _report_cutoffs(cut, f"max_tokens={args.max_solve_tokens}", "raise --max-solve-tokens if this is not intended")
    if cut := _unsolved_attempts("thinking_budget_cutoff"):
        # The control file changes the budget during a run. The next run starts with `coming`.
        budgets = sorted({budget for attempts in cut for _, budget in attempts})
        controlled = rec.effective_caps["control_file_thinking_budget_tokens"]
        coming = args.thinking_budget if controlled is None else controlled
        setting = "--thinking-budget" if controlled is None else f"thinking_budget_tokens in {args.control_file}"
        if 0 < coming <= budgets[-1]:
            way_out = f"raise {setting} if this is not intended"
        else:
            way_out = f"the same command asks again with {coming if coming > 0 else 'no'} tokens from {setting}"
        _report_cutoffs(cut, f"a thinking budget of {' to '.join(map(str, budgets[:1] + budgets[1:][-1:]))} tokens", way_out)
    if failed := _unsolved_attempts("error"):
        print(
            f"[harvest] {len(failed)} item(s) have no verdict because teacher calls failed, for example "
            f"{failed[0][-1][0].partition(':')[2][:300]}. Run the same command again to retry them",
            file=sys.stderr,
        )
    return 0


def _cmd_data_inspect(args: argparse.Namespace) -> int:
    insp = inspect_asset_content(args.path)
    print(json.dumps(dataclasses.asdict(insp), indent=2))
    return 0


def _cmd_data_mark(args: argparse.Namespace) -> int:
    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    lics = [x.strip() for x in args.licences.split(",") if x.strip()]
    man = mark_asset(
        args.asset_dir,
        asset_id=args.asset_id,
        kind=args.kind,
        version=args.version,
        held_out=args.held_out,
        never_train=args.never_train,
        ephemeral_distill=args.ephemeral_distill,
        thinking_policy=args.thinking_policy,
        teacher_model=args.teacher_model,
        teacher_revision=args.teacher_revision,
        teacher_quantization=args.teacher_quantization,
        logit_softcap=args.logit_softcap,
        source_dataset_path=(args.source_dataset or None),
        accept_findings=args.accept_findings,
        languages=langs,
        licences=lics,
        quality_tier=args.quality_tier,
    )
    print(
        json.dumps(
            {
                "id": man["id"],
                "kind": man["kind"],
                "version": man["version"],
                "drive_tag": man["drive_tag"],
                "held_out": man["held_out"],
                "never_train": man["never_train"],
                "file_count": man["file_count"],
                "total_bytes": man["total_bytes"],
                "lifecycle": man["metadata"]["lifecycle"],
                "thinking": man["metadata"]["thinking"],
                "distillation": man["metadata"]["distillation"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_data_verify(args: argparse.Namespace) -> int:
    rec = verify_asset(
        args.asset_dir,
        check_secrets=not args.no_secret_scan,
        require_shard_hashes=not args.allow_unstamped_shards,
    )
    print(json.dumps(dataclasses.asdict(rec), indent=2))
    return 0 if rec.passed else 2


def _cmd_data_seal(args: argparse.Namespace) -> int:
    rec = seal_asset(
        args.asset_dir,
        remote_root=args.remote,
        purge_local_payload=args.purge_local,
        allow_ephemeral=args.allow_ephemeral,
        low_priority=args.low_priority,
        rclone_bin=args.rclone_bin,
        dry_run=args.dry_run,
    )
    print(json.dumps(dataclasses.asdict(rec), indent=2))
    return 0


def _cmd_data_restore(args: argparse.Namespace) -> int:
    rec = restore_sealed_asset(
        args.asset_dir,
        remote_override=args.remote_override,
        rclone_bin=args.rclone_bin,
    )
    print(json.dumps(dataclasses.asdict(rec), indent=2))
    return 0 if rec.passed else 2


def _cmd_data_clean(args: argparse.Namespace) -> int:
    rec = clean_workspace_storage(
        args.roots,
        ceiling_gib=args.ceiling_gib,
        max_unconsumed_distill_age_hours=args.max_age_hours,
        clean_intermediate_checkpoints=args.include_intermediate_ckpts,
        dry_run=not args.apply,
    )
    print(json.dumps(dataclasses.asdict(rec), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="myron",
        description="myron: Dual-backend (PyTorch CUDA + Apple MLX) post-training & distillation engine",
    )
    sub = p.add_subparsers(dest="command", required=True)

    from myron.recipes.qwen_style.train import add_arguments
    add_arguments(sub.add_parser("train-style", help="Train a PEFT text classifier on frozen Qwen weights"))
    sub.add_parser("quant", add_help=False,
                   help="Quantization tools (formerly the drinkme CLI); run 'myron quant --help'")
    sub.add_parser("dflash2", add_help=False,
                   help="Regenerate data and fine-tune DFlash2 drafters against the served target; 'myron dflash2 --help'")
    sub.add_parser("tether", add_help=False,
                   help="Train Qwen4 Tether drafters against a live vLLM teacher; 'myron tether --help'")
    sub.add_parser("pair-specialist", add_help=False,
                   help="Tell two authors apart with small models; 'myron pair-specialist --help'")
    sub.add_parser("author-writer", add_help=False,
                   help="Train and read p(answer | author) on packed rows; 'myron author-writer --help'")
    sub.add_parser("coserve", add_help=False,
                   help="Serve a quantized model with vLLM and train QLoRA on the same base; 'myron coserve --help'")
    sub.add_parser("onboard", add_help=False,
                   help="Run topology, quantization, packed_varlen, layer-fusion, and drafter preflight on any model; 'myron onboard --help'")

    audit_field_help = (
        "Column that holds the content of a row, such as input, context, image or spec_text. "
        "Rows are compared by it, not by the prompt beside it"
    )

    # 1. audit-leak
    p_leak = sub.add_parser("audit-leak", help="Run LeakageGuard shingle/exact/group check against held-out evals")
    p_leak.add_argument("--train-jsonl", nargs="+", required=True)
    p_leak.add_argument("--eval-jsonl", nargs="+", required=True)
    p_leak.add_argument("--shingle-k", type=int, default=12)
    p_leak.add_argument("--audit-field", default="", help=audit_field_help)
    p_leak.set_defaults(func=_cmd_audit_leak)

    # 2. capture-topk
    p_cap = sub.add_parser("capture-topk", help="Capture bit-packed Top-K white-box teacher shards (~580x-985x compression)")
    p_cap.add_argument("--teacher", required=True, help="HuggingFace teacher model ID or local path")
    p_cap.add_argument("--tokenizer", default="", help="Optional tokenizer ID (defaults to --teacher)")
    p_cap.add_argument("--train-jsonl", required=True, help="Input chat JSONL (`messages` or `prompt`/`response`)")
    p_cap.add_argument("--shard-dir", required=True, help="Output directory for bit-packed safetensors shards")
    p_cap.add_argument("--top-k", type=int, default=128)
    p_cap.add_argument("--batch-size", type=int, default=4)
    p_cap.add_argument("--max-length", type=int, default=2048)
    p_cap.add_argument("--world-size", type=int, default=1, help="Target student GPU world_size for length-matched grouping")
    p_cap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p_cap.set_defaults(func=_cmd_capture_topk)

    # 3. train
    p_tr = sub.add_parser("train", help="Train LoRA/RsLoRA/DoRA via SFT, SMPO/DPO, or 0-GiB-teacher Top-K KD (1 GPU or torchrun)")
    p_tr.add_argument("--model", required=True, help="HuggingFace student model ID or local path")
    p_tr.add_argument(
        "--out-dir", required=True,
        help="Run directory for logs, checkpoints, and exported PEFT adapter. The same command resumes its last "
        "checkpoint; other data, weights or training settings are refused",
    )
    p_tr.add_argument("--mode", choices=("sft", "smpo", "dpo", "topk_kd"), default="sft")
    p_tr.add_argument(
        "--train-jsonl", default=None,
        help="Training JSONL (required for sft/smpo/dpo). With topk_kd: optionally the JSONL the shards were captured from. "
        "--eval-jsonl is then audited against its rows, with their group and hex fields, instead of the decoded shards. "
        "The shard manifest has to name that JSONL: capture-topk records it, and so does data mark --source-dataset",
    )
    p_tr.add_argument("--shard-dir", default=None, help="Bit-packed Top-K shard dir (required for topk_kd)")
    p_tr.add_argument("--eval-jsonl", default=None, help="Optional multi-slice validation JSONL (`slice` field activates ValDeltaGate)")
    p_tr.add_argument("--lora-r", type=int, default=16)
    p_tr.add_argument("--lora-alpha", type=float, default=32.0)
    p_tr.add_argument("--lora-targets", default="all-linear", help="'all-linear' or comma-separated projection suffixes")
    p_tr.add_argument("--use-rslora", action="store_true")
    p_tr.add_argument("--use-dora", action="store_true")
    p_tr.add_argument("--steps", type=int, default=200, help="Total optimizer steps; more than before continues a finished run")
    p_tr.add_argument("--lr", type=float, default=1.5e-4)
    p_tr.add_argument("--batch-size", type=int, default=4)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--max-length", type=int, default=2048)
    p_tr.add_argument("--chunk-size", type=int, default=512)
    p_tr.add_argument("--payload-weight", type=float, default=1.0, help="Post-</think> target token weight multiplier")
    p_tr.add_argument("--alpha-kl", type=float, default=0.5, help="Default Top-K KL blend weight in [0, 1]")
    p_tr.add_argument("--target-think-alpha", type=float, default=None, help="Selective KL alpha inside <think>...</think>")
    p_tr.add_argument("--target-payload-alpha", type=float, default=None, help="Selective KL alpha on post-</think> payload")
    p_tr.add_argument("--replay-alpha", type=float, default=None, help="Selective KL alpha on `is_replay` rows")
    p_tr.add_argument("--pref-beta", type=float, default=None,
                      help="smpo/dpo preference beta; default: the mode's own default")
    p_tr.add_argument("--pref-anchor-weight", type=float, default=None,
                      help="smpo/dpo SFT anchor weight on the chosen response; default: the mode's own default")
    p_tr.add_argument("--ema-decay", type=float, default=0.90)
    p_tr.add_argument(
        "--eval-every", type=int, default=None,
        help="Evaluate every N steps and after the last one (default: half of --steps, at least 10). 0 turns evaluation "
        "off: --eval-jsonl is then only audited, and the last step is exported",
    )
    p_tr.add_argument("--ckpt-every", type=int, default=None)
    p_tr.add_argument("--primary-metric", default="primary", help="Target eval slice name to optimize (default: uniform slice mean)")
    p_tr.add_argument("--large-slice-tol", type=float, default=-0.015, help="ValDeltaGate regression tolerance for slices with N>=75")
    p_tr.add_argument("--small-slice-tol", type=float, default=-0.025, help="ValDeltaGate regression tolerance for slices with N<75")
    p_tr.add_argument("--eval-cot-stub", action="store_true", help="Condition answer-only CoT eval rows on masked <think>\\n</think>\\n prefix")
    p_tr.add_argument(
        "--export-peft", default=None,
        help="Optional output path for HuggingFace PEFT adapter directory; other files in it are kept",
    )
    p_tr.add_argument("--wise-ft-attn", type=float, default=None, help="Optional post-train exact linear lora_wise_ft attention alpha")
    p_tr.add_argument("--wise-ft-mlp", type=float, default=None, help="Optional post-train exact linear lora_wise_ft MLP alpha")
    p_tr.add_argument("--keep-shards-unmarked", action="store_true", help="Do not mark EPHEMERAL-DISTILL shards consumed on completion")
    p_tr.add_argument("--clean-used-shards", action="store_true", help="Purge consumed EPHEMERAL-DISTILL shard binaries immediately after training")
    p_tr.add_argument("--audit-shingle-k", type=int, default=12, help="Word-shingle length for pre-flight eval leakage audit")
    p_tr.add_argument("--audit-field", default="", help=audit_field_help)
    p_tr.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p_tr.add_argument("--no-grad-ckpt", action="store_true")

    def fraction(text: str) -> float | str:
        return text if text == "auto" else float(text)

    p_tr.add_argument(
        "--grad-ckpt-fraction",
        type=fraction,
        default="auto",
        help="Fraction of decoder layers with activation checkpointing (1.0 all, 0.0 none): lower is faster and uses "
        "more memory. 'auto' tries the widest micro-batch first and checkpoints only what free GPU memory requires "
        "(default: auto)",
    )
    p_tr.add_argument(
        "--subspace-text",
        default=None,
        help="Plain text file of general text (4,096 tokens are read). Keeps the LoRA update out of the input directions "
        "that text uses, so the model forgets less. Off by default",
    )
    p_tr.add_argument(
        "--subspace-energy", type=float, default=None,
        help="Share of the general text's input energy that --subspace-text protects, in (0, 1). Default 0.90",
    )
    p_tr.add_argument("--seed", type=int, default=42, help="Seeds the initial adapter, the batch order and training")
    p_tr.set_defaults(func=_cmd_train)

    # 4. wise-ft
    p_wf = sub.add_parser("wise-ft", help="Merge 1+ PEFT adapters via Thin-QR SVD weight-space SWA soup + stage-anchored WiSE-FT")
    p_wf.add_argument("--adapters", nargs="+", required=True, help="One or more PEFT adapter directories")
    p_wf.add_argument("--anchor-adapter", default="", help="Optional Stage-A anchor PEFT directory for `(1 - alpha) ΔW_anchor + alpha ΔW_soup`")
    p_wf.add_argument("--out-dir", required=True, help="Output PEFT adapter directory")
    p_wf.add_argument("--attn-alpha", type=float, default=0.94)
    p_wf.add_argument("--mlp-alpha", type=float, default=0.88)
    p_wf.add_argument(
        "--base",
        default="",
        help="Base model directory or Hub id; required to merge DoRA adapters exactly",
    )
    p_wf.set_defaults(func=_cmd_wise_ft)

    # 5. harvest
    p_hv = sub.add_parser("harvest", help="Run verifier-gated teacher harvesting with Roofline pace telemetry & live control.json")
    p_hv.add_argument("--input-jsonl", required=True)
    p_hv.add_argument(
        "--output-jsonl", required=True,
        help="Verified traces. OUTPUT.cache.jsonl beside it keeps every verdict for a rerun, which verifies the cached "
        "traces again and retries items whose calls failed or that were rejected under other teacher settings",
    )
    p_hv.add_argument("--model", default="qwen4-max", help="Comma-separated teacher model cascade")
    p_hv.add_argument("--compaction-models", default="", help="Model(s) for the calls of --cot-max-words, also ones that are not in --model")
    p_hv.add_argument("--base-url", default="")
    p_hv.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_hv.add_argument("--qwen-subscription", action="store_true", help="Authenticate via local Qwen CLI OAuth subscription")
    p_hv.add_argument("--system-prompt", default="Solve accurately step by step.")
    p_hv.add_argument("--concurrency", type=int, default=8)
    p_hv.add_argument(
        "--max-turns", type=int, default=2,
        help="Verification turns per item; turn k samples at temperature min(1.0, 0.25*(k-1))",
    )
    p_hv.add_argument(
        "--thinking-budget", type=int, default=0,
        help="Teacher thinking token cap; 0 (default) sends none and never cuts reasoning. "
        "Replies whose reasoning the budget ended are rejected and counted",
    )
    p_hv.add_argument(
        "--max-solve-tokens", type=int, default=32768,
        help="Output token cap per solve call (thinking budget is added on top). Calls that hit it are rejected and counted",
    )
    p_hv.add_argument(
        "--cot-max-words", type=int, default=0,
        help="> 0 rewrites verified <think> traces longer than this with a compaction call; 0 keeps teacher reasoning verbatim",
    )
    p_hv.add_argument(
        "--max-stream-seconds", type=float, default=0.0,
        help="Per-call wall-clock limit before failing over to the next model; <= 0 (default) disables it. "
        "Stalled streams are still cut by the min tok/s floor",
    )
    p_hv.add_argument("--rpm-limit", type=int, default=0)
    p_hv.add_argument("--tpm-limit", type=int, default=0)
    p_hv.add_argument("--status-file", default="")
    p_hv.add_argument(
        "--control-file", default="",
        help="JSON file that is read again during the run; its thinking_budget_tokens replaces --thinking-budget",
    )
    p_hv.add_argument("--boxed-exact", action="store_true", help="Verify \\boxed{answer} against `answer` field")
    p_hv.set_defaults(func=_cmd_harvest)

    # 6. data (strict data governance: inspect, mark, verify, seal, restore, clean)
    p_dt = sub.add_parser(
        "data",
        help="Strict data governance: mark thinking/temp-distillation/held-out, verify SHA-256, seal to Drive, and clean storage",
    )
    dt_sub = p_dt.add_subparsers(dest="data_command", required=True)

    p_di = dt_sub.add_parser("inspect", help="Inspect thinking traces, teacher provenance, and row-level held-out markers")
    p_di.add_argument("path", help="Dataset/eval/shard directory or JSONL file")
    p_di.set_defaults(func=_cmd_data_inspect)

    p_dm = dt_sub.add_parser("mark", help="Write NEVER-TRAIN / EPHEMERAL-DISTILL markers, README.md, and SHA-256 MANIFEST.json")
    p_dm.add_argument("asset_dir", help="Target asset directory")
    p_dm.add_argument("--id", required=True, dest="asset_id", help="Canonical asset identifier")
    p_dm.add_argument("--kind", required=True, help="datasets, evals, corpora, checkpoints, receipts, or harness")
    p_dm.add_argument("--version", default="v1")
    p_dm.add_argument("--held-out", action="store_true", help="Mark as held out (writes NEVER-TRAIN.txt). Data needs kind evals")
    p_dm.add_argument("--never-train", action="store_true", help="Forbid training without marking as evaluation benchmark")
    p_dm.add_argument("--ephemeral-distill", action="store_true", help="Mark as temporary teacher distillation artifact eligible for post-use cleanup")
    p_dm.add_argument("--thinking-policy", choices=("auto", "required", "forbidden"), default="auto")
    p_dm.add_argument("--teacher-model", default="")
    p_dm.add_argument("--teacher-revision", default="")
    p_dm.add_argument("--teacher-quantization", default="")
    p_dm.add_argument("--logit-softcap", type=float, default=None)
    p_dm.add_argument("--source-dataset", default="", help="Source JSONL or asset directory. Records its SHA-256; for Top-K shards its rows also decide the thinking policy")
    p_dm.add_argument(
        "--accept-findings", action="append", default=[], metavar="GLOB",
        help="Files that you have checked yourself: what the secret scan reports in them goes into MANIFEST.json instead of stopping the mark. Repeatable",
    )
    p_dm.add_argument("--languages", default="", help="Comma-separated ISO codes or language names")
    p_dm.add_argument("--licences", default="", help="Comma-separated licence identifiers")
    p_dm.add_argument("--quality-tier", default="verified")
    p_dm.set_defaults(func=_cmd_data_mark)

    p_dv = dt_sub.add_parser("verify", help="Verify MANIFEST.json / shard_manifest.json SHA-256 integrity, markers, and secret hygiene")
    p_dv.add_argument("asset_dir")
    p_dv.add_argument("--no-secret-scan", action="store_true")
    p_dv.add_argument("--allow-unstamped-shards", action="store_true")
    p_dv.set_defaults(func=_cmd_data_verify)

    p_ds = dt_sub.add_parser("seal", help="Seal verified asset to Drive/remote (<remote>/<kind>/<id>/<version>/), verify one-way, and optionally purge local bulky files")
    p_ds.add_argument("asset_dir")
    p_ds.add_argument("--remote", default="drive:ml-library", help="rclone remote root (e.g. drive:ml-library) or local archive directory")
    p_ds.add_argument("--purge-local", action="store_true", help="Leave compressed metadata stub + SEALED_ON_DRIVE.txt after one-way check succeeds")
    p_ds.add_argument("--allow-ephemeral", action="store_true", help="Permit sealing an EPHEMERAL-DISTILL asset")
    p_ds.add_argument("--low-priority", action="store_true", help="Run transfer under low CPU/IO weight (systemd-run when available)")
    p_ds.add_argument("--rclone-bin", default="rclone")
    p_ds.add_argument("--dry-run", action="store_true")
    p_ds.set_defaults(func=_cmd_data_seal)

    p_dr = dt_sub.add_parser("restore", help="Restore a SEALED_ON_DRIVE.txt stub and verify every SHA-256 in MANIFEST.json")
    p_dr.add_argument("asset_dir")
    p_dr.add_argument("--remote-override", default="")
    p_dr.add_argument("--rclone-bin", default="rclone")
    p_dr.set_defaults(func=_cmd_data_restore)

    p_dc = dt_sub.add_parser("clean", help="Clean consumed EPHEMERAL-DISTILL shards and enforce disk ceilings (protects NEVER-TRAIN & unsealed datasets)")
    p_dc.add_argument("roots", nargs="+", help="One or more workspace/data directories to scan")
    p_dc.add_argument("--ceiling-gib", type=float, default=None, help="Optional target disk ceiling in GiB")
    p_dc.add_argument("--max-age-hours", type=float, default=None, help="Also clean unconsumed ephemeral distillation older than H hours")
    p_dc.add_argument("--include-intermediate-ckpts", action="store_true", help="Also prune step_* checkpoints when best/ exists")
    p_dc.add_argument("--apply", action="store_true", help="Execute deletions (defaults to safe dry-run)")
    p_dc.set_defaults(func=_cmd_data_clean)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:2] == ["quant", "export"]:
        from myron.quant.export.cli import main as export_main
        return int(export_main(argv[2:]) or 0)
    if argv[:1] == ["dflash2"]:
        from myron.dflash2.cli import main as dflash2_main
        return int(dflash2_main(argv[1:]) or 0)
    if argv[:1] == ["author-writer"]:
        from myron.recipes.author_writer_cli import main as author_writer_main
        return author_writer_main(argv[1:])
    if argv[:1] == ["pair-specialist"]:
        from myron.recipes.pair_specialist_cli import main as pair_specialist_main
        return pair_specialist_main(argv[1:])
    if argv[:1] == ["tether"]:
        from myron.tether.cli import main as tether_main
        return int(tether_main(argv[1:]) or 0)
    if argv[:1] == ["coserve"]:
        from myron.coserve.cli import main as coserve_main
        return int(coserve_main(argv[1:]) or 0)
    if argv[:1] == ["onboard"]:
        from myron.onboard import main as onboard_main
        return int(onboard_main(argv[1:]) or 0)
    if argv[:1] == ["quant"]:
        from myron.quant.cli import main as quant_main
        return int(quant_main(argv[1:]) or 0)
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
