from __future__ import annotations

"""First-class ExLlamaV3 streaming quantization, empirical 2D convex-hull probing, and zero-leakage evaluation utilities.

Encapsulates architecture-safe invariants learned across DeepSeek-V4.1 and Qwen4 MoE:
  1. Exclude synthetic uniform `random_data` (`torch.randint`) from evaluation sets and clean text calibration rows,
     and enforce strict SHA-256 / token-sequence disjointness between calibration and evaluation corpora.
  2. Call `model.prepare_inputs(seq, params)` per sequence before module streaming (handling RoPE/mRoPE and GDN recurrence),
     and flush deferred `HyperConnection` / `GatedResidual` updates (`hc_flush(params)`).
  3. Overlay BOTH routed experts (`gates`, `ups`, `downs`) AND `shared_experts` (`GatedMLP`), preserving `out_dtype`
     (`fp32` on `down_proj`), and rebuild `MultiLinear` + `BC_BlockSparseMLP` (`support_fused == True`) after every layer
     so downstream layers calibrate on the exact fused CUDA execution trajectory.
  4. Quantize `lm_head` sequentially against the final post-mixer hidden states (`H_final`) when requested.
  5. Construct ExLlamaV3 `Cache(model, ...)` BEFORE `model.load(...)` during VRAM-capped benchmarking.
"""

import hashlib
import json
import os
import warnings
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

from .artifacts import sha

if TYPE_CHECKING:
    import torch

# Bump when the same inputs would give other calibration rows, another panel or other decision ids.
_CAL_EVAL_FORMAT = 2


def _bundled_text_dir() -> str:
    from exllamav3.conversion import calibration_data as cd

    return os.path.join(os.path.dirname(os.path.abspath(cd.__file__)), "standard_cal_data")


def get_clean_exl3_text_rows(tokenizer, rows: int, columns: int = 2048) -> List["torch.Tensor"]:
    """Pull multi-domain text rows from ExLlamaV3's bundled standard sources while EXCLUDING uniform `random_data`."""
    from exllamav3.conversion import calibration_data as cd

    data_dir = _bundled_text_dir()
    files = [
        ("c4.utf8", 20, cd.shuffle_lines),
        ("code.utf8", 25, cd.split_raw),
        ("multilingual.utf8", 12, cd.shuffle_lines),
        ("technical.utf8", 13, cd.split_raw),
        ("wiki.utf8", 40, cd.split_wiki),
        ("tiny.utf8", 5, cd.split_tiny),
    ]
    dist_sum = sum(w for _, w, _ in files)
    out = []
    for idx, (filename, weight, processor) in enumerate(files):
        target = max(1, int(round(weight / dist_sum * rows))) if idx + 1 < len(files) else max(1, rows - len(out))
        with open(os.path.join(data_dir, filename), "r", encoding="utf8") as f:
            txt = f.read()
        out.extend(processor(txt, target, columns, tokenizer))
        if len(out) >= rows:
            break
    return out[:rows]


class _Exl3SegmentTokenizer:
    """Adapts an ExLlamaV3 Tokenizer to Qwen4ChatEncoder's `TokenizerProtocol` without requiring `transformers`."""

    def __init__(self, exl_tok):
        self._tok = exl_tok

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
        if not text:
            return []
        t = self._tok.encode(text, add_bos=False, add_eos=False, encode_special_tokens=allow_special)
        return t.flatten().tolist()

    def decode(self, token_ids, **kwargs) -> str:
        import torch
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self._tok.decode(torch.tensor(token_ids, dtype=torch.long), decode_special_tokens=True)


def _load_qwen4_chat_encoder(model_dir: str, exl_tok):
    """Load official Qwen4ChatEncoder bound to ExLlamaV3's tokenizer if `encoding_qwen4.py` is present."""
    import importlib.util
    import sys as _sys

    enc_p = os.path.join(model_dir, "encoding_qwen4.py")
    if not os.path.exists(enc_p):
        return None
    spec_e = importlib.util.spec_from_file_location("qwen4_enc_mod", enc_p)
    mod_e = importlib.util.module_from_spec(spec_e)
    _sys.modules["qwen4_enc_mod"] = mod_e
    spec_e.loader.exec_module(mod_e)
    return mod_e.Qwen4ChatEncoder(_Exl3SegmentTokenizer(exl_tok))


def render_chat_record(record: dict, qwen4_enc, exl_tok, max_len: int = 2048) -> Tuple[List[int], List[int]]:
    """Render an OpenAI-format chat record to `(token_ids, score_mask)` where `score_mask[t] == 1` iff position `t`
    predicts an assistant-generated token (`token_ids[t + 1]`)."""
    msgs = list(record.get("messages") or [])
    sys_txt = (record.get("system") or "").strip()
    if sys_txt and (not msgs or msgs[0].get("role") != "system"):
        msgs.insert(0, {"role": "system", "content": sys_txt})

    if qwen4_enc is not None:
        effort = record.get("effort")
        if effort not in ("off", "low", "high", "xhigh"):
            effort = None
        try:
            ids, labels = qwen4_enc.render_tokens_and_labels(msgs, None, reasoning_effort=effort)
        except TypeError:
            ids, labels = qwen4_enc.render_tokens_and_labels(msgs, None)
        ids = list(ids[:max_len])
        labels = list(labels[:max_len])
        # labels[pos] != -100 means token `ids[pos]` is an assistant target predicted at logit index `pos - 1`
        score_pos = [1 if (pos + 1 < len(labels) and labels[pos + 1] != -100) else 0 for pos in range(max(0, len(ids) - 1))]
        return ids, score_pos

    # Generic ChatML fallback. ExLlamaV3 writes control tokens out as plain text unless `encode_special_tokens` is set.
    # Message text keeps that default, so a marker quoted inside a message does not open or close a turn.
    def encode(text: str, special: bool) -> List[int]:
        return exl_tok.encode(text, add_bos=False, encode_special_tokens=special).flatten().tolist()

    ids_all: List[int] = []
    is_asst_tok: List[int] = []
    for m in msgs:
        role = m.get("role", "user")
        content = "" if m.get("content") is None else m["content"]
        if not isinstance(content, str) or m.get("tool_calls") or m.get("reasoning_content"):
            raise ValueError(
                f"Generic ChatML covers plain text turns only. This {role} turn has tool calls, reasoning or structured "
                "content, so it needs the model's own chat encoder (encoding_qwen4.py in the tokenizer directory)"
            )
        end = encode("<|im_end|>\n", True)
        if role == "assistant":  # the model writes its reply after a finished header, so the two are tokenized apart
            prompt, reply = encode(f"<|im_start|>{role}\n", True), encode(content, False) + end
        else:  # one piece, as in the rendered template: a leading newline in the text merges with the header's
            prompt, reply = encode("<|im_start|>", True) + encode(f"{role}\n{content}", False) + end, []
        ids_all += prompt + reply
        is_asst_tok += [0] * len(prompt) + [1] * len(reply)
        if len(ids_all) >= max_len:
            break
    ids_all = ids_all[:max_len]
    is_asst_tok = is_asst_tok[:max_len]
    score_pos = [1 if is_asst_tok[pos + 1] else 0 for pos in range(max(0, len(ids_all) - 1))]
    return ids_all, score_pos


def tensors_sha256(tensors: Sequence["torch.Tensor"]) -> str:
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(f"{t.dtype}{tuple(t.shape)}".encode())
        digest.update(t.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def require_same_inputs(path: str, recorded: Optional[dict], inputs: dict) -> None:
    """Refuse a cached file that was built from anything but `inputs`, so one work directory never mixes two runs.

    A file that an older version wrote has no record (`recorded` is None). It is used with a warning."""
    if recorded is None:
        warnings.warn(f"{path} has no record of its inputs and is used unchecked; choose a fresh work directory if a model, "
                      "a file or a setting has changed since it was written", stacklevel=3)
        return
    changed = sorted(k for k in {*recorded, *inputs} if recorded.get(k) != inputs.get(k))
    if changed:
        raise ValueError(f"Cache inputs changed ({', '.join(changed)}) since {path} was written; choose a fresh work directory")


def _cal_eval_inputs(tok_dir: str, eval_jsonl: str, cal_chat_jsonl: Optional[str], **sizes: int) -> dict:
    """Everything the calibration rows, the panel and the decision ids are made from, with files by content."""
    tokenizer = [Path(tok_dir, name) for name in
                 ("config.json", "tokenizer.json", "tokenizer_config.json", "added_tokens.json", "encoding_qwen4.py")]
    return {
        "format": _CAL_EVAL_FORMAT,
        "tokenizer": {p.name: sha(p) for p in tokenizer if p.is_file()},
        "text_sources": {p.name: sha(p) for p in sorted(Path(_bundled_text_dir()).glob("*.utf8"))},
        "eval_jsonl": sha(Path(eval_jsonl)),
        "cal_chat_jsonl": None if cal_chat_jsonl is None else sha(Path(cal_chat_jsonl)),
        **sizes,
    }


def _decision_token_ids(cfg, exl_tok) -> List[int]:
    """The tokens that end a turn, or open or close reasoning or a tool call."""
    eos = cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]
    ids = {int(x) for x in eos if x is not None}
    for marker in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>", "<|endoftext|>"):
        enc = exl_tok.encode(marker, add_bos=False, encode_special_tokens=True)
        if enc.numel() == 1:
            ids.add(int(enc.item()))
    return sorted(ids)


def build_disjoint_cal_and_chat_eval(
    tok_dir: str,
    eval_jsonl: str,
    cal_chat_jsonl: Optional[str],
    out_cache_pt: str,
    cal_text_rows: int = 48,
    cal_chat_rows: int = 48,
    cal_cols: int = 2048,
    eval_per_domain: int = 24,
    eval_max_len: int = 2048,
) -> dict:
    """Build strictly SHA-256-disjoint calibration rows `[N_cal, cal_cols]` and a stratified multi-domain assistant-scored
    evaluation panel from real conversation JSONL files (zero overlap with ExLlamaV3 `standard_cal_data` or calibration).

    `N_cal` is `cal_text_rows + cal_chat_rows`, or `cal_text_rows` alone when `cal_chat_jsonl` is None. A chat file that
    does not exist or cannot fill its rows is an error. The result is cached in `out_cache_pt` with a record of its
    inputs (`payload["inputs"]`), and a later call with other inputs raises instead of returning it. A cache from before
    the record is used with a warning, unless it shows that it is not what this call would build. One that an older
    version left cut short is built again."""
    import torch
    from exllamav3 import Config, Tokenizer

    for use, path in (("evaluation", eval_jsonl), ("chat calibration", cal_chat_jsonl)):
        if path is not None and not os.path.isfile(path):
            raise FileNotFoundError(f"No {use} file at {path!r}")
    inputs = _cal_eval_inputs(
        tok_dir, eval_jsonl, cal_chat_jsonl, cal_text_rows=cal_text_rows, cal_chat_rows=cal_chat_rows,
        cal_cols=cal_cols, eval_per_domain=eval_per_domain, eval_max_len=eval_max_len,
    )
    if zipfile.is_zipfile(out_cache_pt):  # what torch.save writes, unless it is missing or cut short
        payload = torch.load(out_cache_pt, map_location="cpu")
        if payload.get("inputs") is None:
            # Older versions kept no record, passed over a missing or short chat file and wrote the control tokens of
            # generic ChatML as plain text.
            shape = [cal_text_rows + (0 if cal_chat_jsonl is None else cal_chat_rows), cal_cols]
            require_same_inputs(out_cache_pt, {"calibration_shape": list(payload["cal_ids"].shape)}, {"calibration_shape": shape})
            if "encoding_qwen4.py" not in inputs["tokenizer"]:
                raise ValueError(f"Cannot verify {out_cache_pt}: it may hold ChatML markers as plain text; "
                                 "choose a fresh work directory")
            # The ids stay as they are, because a build that has begun with them can only be finished with them.
            cfg = Config.from_directory(tok_dir)
            if missing := sorted({*_decision_token_ids(cfg, Tokenizer.from_config(cfg))} - {*payload["decision_token_ids"]}):
                warnings.warn(f"The decision tokens in {out_cache_pt} are without {missing}, which older versions did not "
                              "find. A fresh work directory has them", stacklevel=2)
        require_same_inputs(out_cache_pt, payload.get("inputs"), inputs)
        return payload

    cfg = Config.from_directory(tok_dir)
    exl_tok = Tokenizer.from_config(cfg)
    qwen4_enc = _load_qwen4_chat_encoder(tok_dir, exl_tok)

    # 1) Build stratified zero-leakage evaluation panel from eval_jsonl
    eval_seqs: List[torch.Tensor] = []
    eval_masks: List[torch.Tensor] = []
    eval_domains: List[str] = []
    eval_hashes = set()
    dom_counts: Dict[str, int] = {}

    with open(eval_jsonl, "r", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            dom = str(r.get("domain") or "general")
            if dom_counts.get(dom, 0) >= eval_per_domain:
                continue
            user_first = next((m.get("content", "") for m in r.get("messages", []) if m.get("role") == "user"), "")
            h_key = hashlib.sha256(user_first.encode("utf8")).hexdigest()
            if h_key in eval_hashes:
                continue
            ids, mask = render_chat_record(r, qwen4_enc, exl_tok, max_len=eval_max_len)
            if len(ids) < 64 or sum(mask) < 24:
                continue
            eval_hashes.add(h_key)
            dom_counts[dom] = dom_counts.get(dom, 0) + 1
            eval_seqs.append(torch.tensor(ids, dtype=torch.long))
            eval_masks.append(torch.tensor(mask, dtype=torch.uint8))
            eval_domains.append(dom)

    # 2) Build clean non-random multi-domain text rows + disjoint packed chat calibration rows
    text_rows = get_clean_exl3_text_rows(exl_tok, cal_text_rows, columns=cal_cols)
    chat_packed: List[torch.Tensor] = []
    chat_rows = 0 if cal_chat_jsonl is None else cal_chat_rows
    if chat_rows > 0:
        buf: List[int] = []
        src_paths = [cal_chat_jsonl]
        if cal_chat_jsonl != eval_jsonl:
            src_paths.append(eval_jsonl)
        for sp in src_paths:
            with open(sp, "r", encoding="utf8") as f:
                for line in f:
                    if len(chat_packed) >= chat_rows:
                        break
                    r = json.loads(line)
                    user_first = next((m.get("content", "") for m in r.get("messages", []) if m.get("role") == "user"), "")
                    h_key = hashlib.sha256(user_first.encode("utf8")).hexdigest()
                    if h_key in eval_hashes:
                        continue
                    ids, _ = render_chat_record(r, qwen4_enc, exl_tok, max_len=cal_cols)
                    if len(ids) < 32:
                        continue
                    buf.extend(ids)
                    while len(buf) >= cal_cols and len(chat_packed) < chat_rows:
                        chat_packed.append(torch.tensor([buf[:cal_cols]], dtype=torch.long))
                        buf = buf[cal_cols:]
            if len(chat_packed) >= chat_rows:
                break
    if (len(text_rows), len(chat_packed)) != (cal_text_rows, chat_rows):
        raise ValueError(
            f"Calibration needs {cal_text_rows} text rows and {chat_rows} chat rows of {cal_cols} tokens, found "
            f"{len(text_rows)} and {len(chat_packed)} (chat file: {cal_chat_jsonl})"
        )

    cal_ids = torch.cat(text_rows + chat_packed, dim=0).to(torch.long).contiguous()
    print(
        f"[exl3_stream] Calibration {tuple(cal_ids.shape)}: {len(text_rows)} text rows and {len(chat_packed)} chat rows. "
        f"Panel: {len(eval_seqs)} conversations {dom_counts}",
        flush=True,
    )
    payload = {
        "cal_ids": cal_ids,
        "eval_seqs": eval_seqs,
        "eval_masks": eval_masks,
        "eval_domains": eval_domains,
        "decision_token_ids": _decision_token_ids(cfg, exl_tok),
        "eval_domain_counts": dom_counts,
        "inputs": inputs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_cache_pt)), exist_ok=True)
    torch.save(payload, out_cache_pt + ".tmp")
    os.replace(out_cache_pt + ".tmp", out_cache_pt)
    return payload


def advance_exl3_module_states(
    model,
    module,
    states: Sequence["torch.Tensor"],
    input_ids: Sequence["torch.Tensor"],
) -> List["torch.Tensor"]:
    """Advance hidden states through one loaded ExLlamaV3 module with full `prepare_inputs` + `hc_flush` safety."""
    import torch
    from exllamav3.modules.hyperconnections import hc_flush

    new_states: List[torch.Tensor] = []
    with torch.inference_mode():
        for r in range(len(states)):
            params = {"attn_mode": "flash_attn_nc", "input_ids": input_ids[r]}
            model.prepare_inputs(input_ids[r], params)
            s = module.prepare_for_device(states[r], params)
            s = module.forward(s, params)
            if "hc_pending" in params:
                hc_flush(params)
            new_states.append(s.cpu())
            del s
    return new_states


def overlay_exl3_moe_layer(
    mlp_module,
    cfg,
    layer_prefix: str,
    layer_tensors_dev: Dict[str, "torch.Tensor"],
    hidden_size: int,
    moe_interm_size: int,
    shared_prefix: Optional[str] = None,
    shared_interm_size: Optional[int] = None,
) -> None:
    """Overlay newly quantized EXL3 routed experts AND optional `shared_experts` into a live `BlockSparseMLP`,
    preserving `out_dtype` (`fp32` on `down_proj`) and rebuilding `MultiLinear` + `BC_BlockSparseMLP` (`support_fused=True`)."""
    from exllamav3.modules.quant.exl3 import LinearEXL3

    for e in range(mlp_module.num_experts):
        for lin_list, pj_dst, inf, outf in (
            (mlp_module.gates, "gate_proj", hidden_size, moe_interm_size),
            (mlp_module.ups, "up_proj", hidden_size, moe_interm_size),
            (mlp_module.downs, "down_proj", moe_interm_size, hidden_size),
        ):
            bk = f"{layer_prefix}.experts.{e}.{pj_dst}"
            prev_dt = getattr(lin_list[e].inner, "out_dtype", None) or getattr(lin_list[e], "out_dtype", None)
            lin_list[e].inner = LinearEXL3(
                cfg, inf, outf,
                suh=layer_tensors_dev[f"{bk}.suh"],
                svh=layer_tensors_dev[f"{bk}.svh"],
                trellis=layer_tensors_dev[f"{bk}.trellis"],
                mul1=layer_tensors_dev.get(f"{bk}.mul1"),
                out_dtype=prev_dt,
                key=bk,
            )
            lin_list[e].quant_type = "exl3"

    if shared_prefix and getattr(mlp_module, "shared_experts", None) is not None:
        se = mlp_module.shared_experts
        s_interm = shared_interm_size or moe_interm_size
        has_se = f"{shared_prefix}.gate_proj.trellis" in layer_tensors_dev
        if has_se:
            for lin_list, pj_dst, inf, outf in (
                (se.gates, "gate_proj", hidden_size, s_interm),
                (se.ups, "up_proj", hidden_size, s_interm),
                (se.downs, "down_proj", s_interm, hidden_size),
            ):
                bk = f"{shared_prefix}.{pj_dst}"
                prev_dt = getattr(lin_list[0].inner, "out_dtype", None) or getattr(lin_list[0], "out_dtype", None)
                lin_list[0].inner = LinearEXL3(
                    cfg, inf, outf,
                    suh=layer_tensors_dev[f"{bk}.suh"],
                    svh=layer_tensors_dev[f"{bk}.svh"],
                    trellis=layer_tensors_dev[f"{bk}.trellis"],
                    mul1=layer_tensors_dev.get(f"{bk}.mul1"),
                    out_dtype=prev_dt,
                    key=bk,
                )
                lin_list[0].quant_type = "exl3"
            if hasattr(se, "multi_gu") and len(se.multi_gu) > 0:
                se.multi_gu[0] = None
            se.bc = None
            se.load_local(se.device, 0)

    mlp_module.batch_recon = None
    mlp_module.bc_routable = None
    mlp_module.load_local()
    mlp_module.load_routing()


def quantize_linear_from_hidden_states(
    W_out_in_fp32: "torch.Tensor",
    X_flat_cpu: "torch.Tensor",
    tok_weights_cpu: Optional["torch.Tensor"],
    k_bits: float,
    seed: int,
    work_dir: str,
    devices: List[int],
    sigma_reg: float = 0.025,
) -> Dict[str, "torch.Tensor"]:
    """Quantize a dense Linear projection (e.g. `lm_head` at `K=6.0`) directly against the final quantized hidden-state
    Hessian `H = X^T X` across `devices`."""
    import torch
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    from .sauce_encoder import _fmt_k

    dev0 = torch.device(f"cuda:{devices[0]}")
    os.makedirs(work_dir, exist_ok=True)
    N = X_flat_cpu.size(0)
    D = X_flat_cpu.size(1)
    H = torch.zeros((D, D), dtype=torch.float32, device=dev0)
    with torch.inference_mode():
        for c in range(0, N, 32768):
            xc = X_flat_cpu[c : c + 32768].to(dev0, torch.float32)
            if tok_weights_cpu is not None:
                xc = xc * tok_weights_cpu[c : c + 32768, None].to(dev0, torch.float32).sqrt()
            H.addmm_(xc.t(), xc)
            del xc

    w_kn = W_out_in_fp32.to(dev0, torch.float32).t().contiguous()
    hd = {
        "H": H,
        "count": max(1, N),
        "finalized": False,
        "num_total": max(1, N) * D,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev0),
        "device": dev0,
        "first_key": "lm_head",
    }
    qa = {
        "K": _fmt_k(k_bits),
        "seed": seed,
        "devices": list(devices),
        "device_ratios": None,
        "apply_out_scales": None,
        "debug_dir": work_dir,
        "mul1": True,
        "scaled_hessian": True,
        "sigma_reg": sigma_reg,
    }
    _, _, out_tensors = quantize_exl3(w_kn, hd, qa, return_weight_q=False)
    return {k: v.detach().cpu().contiguous() for k, v in out_tensors.items()}


def split_probe_rows(n_rows: int, limit: int = 36) -> Tuple[List[int], List[int]]:
    """Row indices `(fit, held_out)` for a layer probe: up to `limit` rows spread over the set, about every third held out.

    Calibration rows come grouped by text source, so a cut by position would test the fit on sources it never saw.
    At least 8 rows stay in the fit."""
    n = min(limit, n_rows)
    n_held = n - max(8, 2 * n // 3)
    if n_held < 1:
        raise ValueError(f"The layer probe needs at least 9 calibration rows, got {n_rows}")
    rows = [i * n_rows // n for i in range(n)]
    held_out = [rows[(2 * j + 1) * n // (2 * n_held)] for j in range(n_held)]
    return [r for r in rows if r not in held_out], held_out


def probe_exl3_layer_2d_eps(
    bf16_dir: str,
    cal_ids: "torch.Tensor",
    layer_id: int = 12,
    top_n_experts: int = 10,
    pairs: Sequence[Tuple[float, float]] = (
        (3.0, 3.0), (3.0, 4.0), (3.5, 3.5), (3.5, 4.0), (3.5, 5.0), (4.0, 4.0), (4.0, 5.0), (5.0, 5.0)
    ),
    device_idx: int = 0,
    work_dir: str = "",
) -> dict:
    """Measure exact held-out SwiGLU relative MSE across 2D `(K_gu, K_down)` pairs on a real model layer.

    The result lists the rows of `cal_ids` it was fitted and tested on."""
    import tempfile
    import torch
    import torch.nn.functional as F
    from exllamav3 import Config, Model
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from .allocator import lower_convex_hull_2d, normalize_empirical_eps_2d
    from .sauce_encoder import encode_swiglu_expert_sauce

    dev = torch.device(f"cuda:{device_idx}")
    work_dir = work_dir or os.path.join(tempfile.gettempdir(), "drinkme_probe_2d")
    os.makedirs(work_dir, exist_ok=True)

    fit_rows, held_out_rows = split_probe_rows(cal_ids.size(0))
    fit_seqs = cal_ids[fit_rows, :1024].contiguous()
    tst_seqs = cal_ids[held_out_rows, :1024].contiguous()

    cfg = Config.from_directory(bf16_dir)
    model = Model.from_config(cfg)

    def _capture_at_layer(seqs):
        states = [seqs[r : r + 1].clone() for r in range(seqs.size(0))]
        saved_ids = [seqs[r : r + 1].clone() for r in range(seqs.size(0))]
        for mod in model.modules:
            is_blk = mod.key.startswith("model.language_model.layers.") and ".ple" not in mod.key
            cfg.stc.begin_deferred_load()
            mod.load(dev if not mod.caps.get("prefer_cpu") else "cpu")
            cfg.stc.end_deferred_load()
            cfg.stc.close()
            if is_blk and int(mod.key.split(".")[-1]) == layer_id:
                xs = []
                mlp = mod.modules[-1]
                orig = mlp.forward

                def _cap(x, params, out_dtype=None):
                    xs.append(x.detach().reshape(-1, x.size(-1)).float().cpu())
                    return torch.zeros_like(x, dtype=out_dtype or x.dtype)

                mlp.forward = _cap
                try:
                    with torch.inference_mode():
                        for r in range(len(states)):
                            p = {"attn_mode": "flash_attn_nc", "input_ids": saved_ids[r]}
                            model.prepare_inputs(saved_ids[r], p)
                            s = mod.prepare_for_device(states[r], p)
                            _ = mod.forward(s, p)
                finally:
                    mlp.forward = orig
                return torch.cat(xs, dim=0), mod
            states = advance_exl3_module_states(model, mod, states, saved_ids)
            mod.unload()
        raise ValueError(f"Layer {layer_id} not found in {bf16_dir}")

    X_fit, mod_tmp = _capture_at_layer(fit_seqs)
    mod_tmp.unload()
    X_tst, mod_l = _capture_at_layer(tst_seqs)
    mlp = mod_l.modules[-1]

    with torch.inference_mode():
        xf_d = X_fit.to(dev, torch.float16)
        zf = mlp.router_pre_norm.forward(xf_d, {}, out_dtype=torch.half) if mlp.router_pre_norm else xf_d
        sel_f, rw_f = mlp.routing_fn(xf_d.size(0), mlp.routing_cfg, zf, {})
        sel_f, rw_f = sel_f.cpu(), rw_f.float().cpu()

        xt_d = X_tst.to(dev, torch.float16)
        zt = mlp.router_pre_norm.forward(xt_d, {}, out_dtype=torch.half) if mlp.router_pre_norm else xt_d
        sel_t, rw_t = mlp.routing_fn(xt_d.size(0), mlp.routing_cfg, zt, {})
        sel_t, rw_t = sel_t.cpu(), rw_t.float().cpu()

        mean_g2 = float(rw_f.square().mean().item())
        H_all = (X_fit.to(dev).t() @ X_fit.to(dev)) / float(X_fit.size(0))
        # The prior stands for the whole layer input, so draw it from all fitted rows, as the Qwen4 build does.
        prior_seed = 4090 + layer_id
        gsamp = torch.Generator(device="cpu").manual_seed(prior_seed)
        xs_d = X_fit[torch.randperm(X_fit.size(0), generator=gsamp)[:1024]].to(dev)

    def _recon_w(inf, outf, d_t):
        lin = LinearEXL3(
            cfg, inf, outf,
            suh=d_t["suh"].to(dev), svh=d_t["svh"].to(dev), trellis=d_t["trellis"].to(dev),
            mul1=d_t.get("mul1").to(dev) if d_t.get("mul1") is not None else None,
            out_dtype=torch.float32, key="probe",
        )
        eye = torch.eye(inf, device=dev, dtype=torch.float16)
        return lin.forward(eye, {}).float().t().contiguous()

    errs = {tuple(p): 0.0 for p in pairs}
    den = 0.0
    cnts = sorted(((int((sel_t == e).sum()), e) for e in range(mlp.num_experts)), reverse=True)
    H_dim = mlp.gates[0].in_features
    M_dim = mlp.gates[0].out_features
    for _, e in cnts[:top_n_experts]:
        W1 = mlp.gates[e].inner.get_weight_tensor().float().t().contiguous().to(dev)
        W3 = mlp.ups[e].inner.get_weight_tensor().float().t().contiguous().to(dev)
        W2 = mlp.downs[e].inner.get_weight_tensor().float().t().contiguous().to(dev)
        tf, sf = (sel_f == e).nonzero(as_tuple=True)
        tt, st = (sel_t == e).nonzero(as_tuple=True)
        if tt.numel() == 0:
            continue
        xe_f, ge_f = X_fit[tf].to(dev), rw_f[tf, sf].to(dev)
        xe_t, ge_t = X_tst[tt].to(dev), rw_t[tt, st].to(dev)
        with torch.inference_mode():
            y_ref = ge_t[:, None] * ((F.silu(xe_t @ W1.t()) * (xe_t @ W3.t())) @ W2.t())
            den += float(y_ref.square().sum().item())
        for kg, kd in pairs:
            tens = encode_swiglu_expert_sauce(
                W1, W3, W2, xe_f, ge_f, torch.ones_like(ge_f), xs_d, H_all, mean_g2,
                k_gu=kg, k_d=kd, limit=0.0, tau=512.0, seed=12000 + e, work_dir=work_dir, device_idx=device_idx,
            )
            with torch.inference_mode():
                Q1 = _recon_w(H_dim, M_dim, tens["w1"])
                Q3 = _recon_w(H_dim, M_dim, tens["w3"])
                Q2 = _recon_w(M_dim, H_dim, tens["w2"])
                y_q = ge_t[:, None] * ((F.silu(xe_t @ Q1.t()) * (xe_t @ Q3.t())) @ Q2.t())
                errs[(kg, kd)] += float((y_ref - y_q).square().sum().item())

    mod_l.unload()
    raw_tbl = {p: errs[p] / max(den, 1e-12) for p in pairs}
    norm_tbl = normalize_empirical_eps_2d(raw_tbl, sauce=True)
    hull = lower_convex_hull_2d(list(pairs), raw_tbl)
    return {
        "layer": layer_id,
        "top_n_experts": top_n_experts,
        "rows": {"fit": fit_rows, "held_out": held_out_rows},
        "prior_seed": prior_seed,
        "eps_2d": {f"{kg}/{kd}": round(raw_tbl[(kg, kd)], 7) for kg, kd in pairs},
        "normalized_eps_2d": {f"{kg}/{kd}": round(norm_tbl[(kg, kd)], 7) for kg, kd in pairs},
        "lower_convex_hull": [list(p) for p in hull],
    }
