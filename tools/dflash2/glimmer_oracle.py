"""Capture the stock MLX target and assistant without importing the torch trainer.

Run in the serving environment on a reserved Apple GPU. The synthetic prompt
is for arithmetic parity only. This file does not read a corpus or train.
"""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx_vlm.models.muse_glimmer.config import TextConfig
from mlx_vlm.models.muse_glimmer.language import LanguageModel
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
from tokenizers import Tokenizer


def load(path, group, prefix=""):
    c = json.loads((path / "config.json").read_text())
    q = c["quantization"]
    if (q.get("mode"), q["bits"], q["group_size"]) != ("affine", 4, group):
        raise ValueError(f"expected affine INT4 G{group}")
    model = (
        LanguageModel(TextConfig.from_dict(c["text_config"]))
        if prefix
        else DFlash2DraftModel(DFlash2Config.from_dict(c))
    )
    weights = {}
    for f in sorted(path.glob("*.safetensors")):
        for key, value in mx.load(str(f)).items():
            if key.startswith(prefix):
                weights[key.removeprefix(prefix)] = value
    if not prefix:
        weights = model.sanitize(weights)
    nn.quantize(
        model,
        group_size=group,
        bits=4,
        mode="affine",
        class_predicate=lambda name, module: name + ".scales" in weights,
    )
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--omlx-vocabulary",
        action="store_true",
        help="Include oMLX's proposal segments for this tokenizer",
    )
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.omlx_vocabulary:
        from omlx.speculative.dflash.selection import (
            grow_tree,
            select_fused,
            top_k_indices,
        )

        if "ranked" not in inspect.signature(grow_tree).parameters:
            raise RuntimeError("this oracle needs oMLX with ranked grow_tree support")
    lm = load(args.target, 64, "language_model.")
    draft = load(args.init, 128)
    draft.bind(lm)
    config = draft.config
    tokenizer = Tokenizer.from_file(str(args.target / "tokenizer.json"))
    tokens = tokenizer.encode(
        "A small library groups borrowed books by the day they are due. "
        "Write a function that returns each day with at least one overdue book, "
        "in chronological order. Explain the empty case.\n\n"
        "def overdue(records, today):\n    days = {due for due, title in records if due < today}\n    return",
        add_special_tokens=False,
    ).ids
    x = mx.array([[lm.config.bos_token_id, *tokens]], mx.int32)
    tapped = []
    last = lm.model(x, capture_layer_ids=config.target_layer_ids, hidden_sink=tapped)
    if len(tapped) != len(config.target_layer_ids):
        raise RuntimeError("missing teacher taps")
    taps = mx.concatenate(tapped, axis=-1)
    # The target uses normalized input embeddings and scaled, capped logits.
    # The draft binds to the raw table and applies its own output settings.
    cap = lm.final_logit_softcapping
    logits = mx.tanh(lm.lm_head(last[:, -8:]) * lm.output_multiplier / cap) * cap
    anchor = mx.argmax(logits[:, -1], axis=-1).astype(mx.int32)
    ctx = draft.hidden_norm(draft.fc(taps))
    save = {
        "ids": x[0],
        "taps": taps[0],
        "final": last[0, -8:],
        "fused": ctx[0],
        "teacher_top": mx.argmax(logits[0], -1).astype(mx.int32),
        "teacher_logits": logits[0, -1],
        "anchor": anchor,
        "layers": mx.array(config.target_layer_ids, mx.int32),
    }
    if args.omlx_vocabulary:
        from omlx.speculative.dflash.vocabulary import (
            _SELECTION_MAX_VOCAB_SHARE,
            RECENT_TOKENS,
            DraftVocabulary,
        )

        vocab = DraftVocabulary.build(lm.lm_head, tokenizer)
        if vocab is None:
            raise ValueError("oMLX could not build a segment plan")
        save["vocab.segment"] = mx.array(vocab._segment_of)
        save["vocab.always"] = mx.array(vocab._always, mx.int32)
        save["vocab.limits"] = mx.array(
            [RECENT_TOKENS, int(_SELECTION_MAX_VOCAB_SHARE * vocab.vocab)], mx.int32
        )
        save["vocab.tokenizer"] = mx.array(
            list(
                hashlib.sha256((args.target / "tokenizer.json").read_bytes()).digest()
            ),
            mx.uint8,
        )
    for width in (8, 16):
        block = mx.concatenate(
            [
                anchor[:, None],
                mx.full((1, width - 1), config.mask_token_id, dtype=mx.int32),
            ],
            axis=1,
        )
        hx = draft._hidden(block, taps, draft.make_cache())[:, 1:]
        unary = draft._logits(hx)
        sel = draft.candidate_selector
        path = sel.select(hx, unary, anchor, None)
        ids = mx.argpartition(unary, -sel.top_k, axis=-1)[..., -sel.top_k :]
        if args.omlx_vocabulary:
            # Compare against the actual fused selector, including its sibling
            # ordering, before the per-request controller trims a live tree.
            ids = top_k_indices(unary, sel.top_k)
            save[f"w{width}.logits"] = unary[0]
            save[f"w{width}.standalone_path"] = path[0]
            path, _ = select_fused(sel, hx, unary, anchor, [None])[0]
            if not mx.all(mx.any(ids == path[..., None], axis=-1)).item():
                raise ValueError("oMLX path and proposal support disagree")
            _, tree = grow_tree(sel, hx, unary, anchor, [None], ranked=True)[0]
            save[f"w{width}.tree_tokens"] = tree.tokens
            save[f"w{width}.tree_paths"] = tree.paths.astype(mx.int32)
            save[f"w{width}.tree_reach"] = tree.reach
            save[f"w{width}.projected"] = sel.hidden_projection(hx)[0]
        prev = mx.concatenate([anchor[:, None], path[:, :-1]], 1)
        unary16 = mx.take_along_axis(unary, ids, axis=-1)
        cast = mx.float32 if args.omlx_vocabulary else unary.dtype
        edges = (
            sel.predecessor_codebook(prev).astype(cast)[:, :, None]
            * sel.hidden_projection(hx).astype(cast)[:, :, None]
        )
        score = unary16.astype(cast) + mx.sum(
            edges * sel.successor_codebook(ids).astype(cast), -1
        )
        rows = ids.reshape(-1)
        head = lm.lm_head
        if args.omlx_vocabulary:
            save[f"w{width}.packed"] = head.weight[rows[:16]]
            save[f"w{width}.scales"] = head.scales[rows[:16]]
            save[f"w{width}.biases"] = head.biases[rows[:16]]
        selected = mx.dequantize(
            head.weight[rows],
            head.scales[rows],
            head.biases[rows],
            group_size=64,
            bits=4,
        )
        for name, value in {
            "emb": draft._embed_input_tokens(block)[0],
            "h": hx[0],
            "prev": prev[0],
            "candidates": ids[0].astype(mx.int32),
            "unary": unary16[0],
            "score": score[0],
            "path": path[0],
            "head": selected,
        }.items():
            save[f"w{width}.{name}"] = value
    mx.eval(save)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(args.out), save)
    print(
        json.dumps(
            {
                "prompt_tokens": x.size,
                "tap_shape": taps.shape,
                "block_widths": [8, 16],
                "peak_bytes": mx.get_peak_memory(),
                "bytes": args.out.stat().st_size,
                "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
