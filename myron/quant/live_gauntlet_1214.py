from __future__ import annotations

"""Live 4-GPU Pipeline-Parallel Generation & 7-Task Verification Gauntlet for our assembled, TP=2 rank-blocked
DeepSeek-V4.1-Flash-1214 EXL3 checkpoint.

Loads 100% of weights, EXL3 2D-Staircase routed experts (un-rankblocking [2, R, C/2, W] -> [R, C, W] on load),
EXL3 dense linears (wq_a, wkv, wq_b K5, wo_a K6, wo_b K5, shared_experts K5), EXL3 K6 LM head, 203 GB Engram,
tokenizer, and encoding.py exclusively from the assembled rank-blocked checkpoint directory across 4x RTX PRO 6000 GPUs.
"""

import argparse
import contextlib
import json
import os
import re
import sys
import time
import traceback
from typing import Dict, List


def build_pp4_exl3_engine(final_ckpt: str, ref_ckpt: str, quant_scripts_dir: str, max_seq_len: int = 4096):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from exllamav3.modules.quant.exl3 import LinearEXL3

    sys.path.insert(0, quant_scripts_dir)
    sys.path.insert(0, os.path.join(final_ckpt, "encoding"))
    from dsv41q.overlay import overlay_block  # noqa: E402
    from dsv41q.refmodel import (  # noqa: E402
        Checkpoint,
        DiskEngramEmbedding,
        _NoTable,
        _block_without_experts,
        _dequant_block_fp8,
        _load_state,
        load_reference,
        model_args,
    )

    t0 = time.time()
    model_mod, _, engram_mod = load_reference(ref_ckpt)
    _orig_wtk = model_mod.get_window_topk_idxs
    model_mod.get_window_topk_idxs = lambda *a, **kw: _orig_wtk(*a, **kw).to(torch.cuda.current_device())
    args = model_args(ref_ckpt, 1, max_seq_len)
    tokenizer = AutoTokenizer.from_pretrained(final_ckpt)
    ckpt = Checkpoint(final_ckpt)

    dev0 = torch.device("cuda:0")
    dev_last = torch.device("cuda:3")
    torch.cuda.set_device(dev0)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(dev0)

    engram_layout = engram_mod.EngramLayout.from_args(args)
    engram_hash = engram_mod.NgramHashState(args, engram_layout, tokenizer)
    embed_w = ckpt.get("embed.weight", dev0).to(torch.bfloat16)
    norm_w = ckpt.get("norm.weight", dev_last).to(torch.float32)

    # Load EXL3 K6 LM head from model-exl3-head.safetensors on cuda:3
    head_pieces = {}
    with safe_open(os.path.join(final_ckpt, "model-exl3-head.safetensors"), framework="pt", device=str(dev_last)) as sf:
        for k in sf.keys():
            if k.startswith("head."):
                head_pieces[k.split(".", 1)[1]] = sf.get_tensor(k)
    tr_h = head_pieces["trellis"]
    head_exl3 = LinearEXL3(
        None,
        tr_h.shape[0] * 16,
        tr_h.shape[1] * 16,
        suh=head_pieces["suh"],
        svh=head_pieces["svh"],
        trellis=tr_h,
        mcg=head_pieces.get("mcg"),
        mul1=head_pieces.get("mul1"),
    )

    class Exl3RoutedMoEFFN(nn.Module):
        def __init__(self, orig_ffn, w1_list, w3_list, w2_list, limit: float):
            super().__init__()
            self.gate = orig_ffn.gate
            self.shared_experts = orig_ffn.shared_experts
            self.w1_list = w1_list
            self.w3_list = w3_list
            self.w2_list = w2_list
            self.n_routed_experts = len(w1_list)
            self.dim = orig_ffn.dim
            self.limit = float(limit)

        @torch.inference_mode()
        def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
            orig_shape = x.shape
            xf = x.reshape(-1, self.dim)
            T = xf.size(0)
            weights, indices = self.gate(xf, None if image_mask is None else image_mask.flatten())
            y = self.shared_experts(xf).float()
            xh = xf.to(torch.float16).contiguous()
            lim = self.limit

            if T == 1:
                idx0 = indices[0].tolist()
                w0 = weights[0].tolist()
                for e, g_val in zip(idx0, w0):
                    g_out = self.w1_list[e].forward(xh, {}).float()
                    u_out = self.w3_list[e].forward(xh, {}).float()
                    if lim > 0:
                        g_out = g_out.clamp(max=lim)
                        u_out = u_out.clamp(-lim, lim)
                    act = (F.silu(g_out) * u_out * float(g_val)).to(torch.float16).contiguous()
                    y += self.w2_list[e].forward(act, {}).float()
                return y.to(x.dtype).view(orig_shape)

            flat_e = indices.flatten().long()
            flat_w = weights.flatten().float()
            tok_rep = torch.arange(T, device=x.device).unsqueeze(1).expand(T, indices.size(1)).reshape(-1)
            order = torch.argsort(flat_e)
            sorted_e = flat_e[order]
            sorted_tok = tok_rep[order]
            sorted_w = flat_w[order]
            ecounts = torch.bincount(sorted_e, minlength=self.n_routed_experts).tolist()

            cur = 0
            for e, cnt in enumerate(ecounts):
                if cnt == 0:
                    continue
                tok_e = sorted_tok[cur : cur + cnt]
                w_e = sorted_w[cur : cur + cnt, None]
                cur += cnt
                xe = xh[tok_e].contiguous()
                g_out = self.w1_list[e].forward(xe, {}).float()
                u_out = self.w3_list[e].forward(xe, {}).float()
                if lim > 0:
                    g_out = g_out.clamp(max=lim)
                    u_out = u_out.clamp(-lim, lim)
                act = (F.silu(g_out) * u_out * w_e).to(torch.float16).contiguous()
                ye = self.w2_list[e].forward(act, {}).float()
                y.index_add_(0, tok_e, ye)
            return y.to(x.dtype).view(orig_shape)

    layers = []
    layer_devs = []
    print(f"[live_1214] Loading 40 layers from rank-blocked checkpoint {final_ckpt} across cuda:0..3...", flush=True)
    for l in range(args.n_layers):
        dev_l = torch.device(f"cuda:{l // 10}")
        layer_devs.append(dev_l)
        torch.cuda.set_device(dev_l)
        torch.set_default_device(dev_l)

        saved_pee = model_mod.ParallelEngramEmbedding
        model_mod.ParallelEngramEmbedding = _NoTable
        try:
            with torch.device(dev_l):
                blk = _block_without_experts(model_mod, l, args, engram_layout)
        finally:
            model_mod.ParallelEngramEmbedding = saved_pee
        blk = blk.to(dev_l)

        # Load non-EXL3 block state (norms, hc, router gate, compressor, indexer, sinks) strictly from FINAL_CKPT
        prefix = f"layers.{l}."
        exl3_file = f"model-exl3-L{l:02d}.safetensors"
        want = [
            n for n in ckpt.names(prefix)
            if ckpt.weight_map[n] != exl3_file and not n[len(prefix):].startswith("engram.embed.")
        ]
        sd = {n[len(prefix):]: t for n, t in ckpt.get_many(want, dev_l).items()}
        if "attn.wo_a.weight" in sd:
            sd["attn.wo_a.weight"] = _dequant_block_fp8(sd["attn.wo_a.weight"], sd.pop("attn.wo_a.scale"))
        _load_state(blk, sd)
        del sd
        if blk.engram is not None:
            blk.engram.embed = DiskEngramEmbedding(ckpt, l)

        # Load layer EXL3 shard (routed experts + dense linears), un-rankblocking [2, R, C/2, W] w1/w3 trellises
        dense_tens = {}
        exp_pieces: Dict[tuple, dict] = {}
        with safe_open(os.path.join(final_ckpt, exl3_file), framework="pt", device=str(dev_l)) as sf:
            for k in sf.keys():
                v = sf.get_tensor(k)
                if ".ffn.experts." in k:
                    # layers.L.ffn.experts.E.wN.piece
                    pts = k.split(".")
                    e_id, pj, pc = int(pts[4]), pts[5], pts[6]
                    if pc == "trellis" and v.ndim == 4:
                        # Un-rankblock [tp=2, R, C/2, W] -> [R, C, W]
                        v = torch.cat([v[0], v[1]], dim=1).contiguous()
                    exp_pieces.setdefault((e_id, pj), {})[pc] = v
                else:
                    dense_tens[k] = v

        overlaid = overlay_block(blk, l, dense_tens)
        del dense_tens

        w1_list, w3_list, w2_list = [], [], []
        for e in range(args.n_routed_experts):
            d1, d3, d2 = exp_pieces[(e, "w1")], exp_pieces[(e, "w3")], exp_pieces[(e, "w2")]
            w1_list.append(LinearEXL3(None, 5120, 2304, suh=d1["suh"], svh=d1["svh"], trellis=d1["trellis"], mcg=d1.get("mcg"), mul1=d1.get("mul1")))
            w3_list.append(LinearEXL3(None, 5120, 2304, suh=d3["suh"], svh=d3["svh"], trellis=d3["trellis"], mcg=d3.get("mcg"), mul1=d3.get("mul1")))
            w2_list.append(LinearEXL3(None, 2304, 5120, suh=d2["suh"], svh=d2["svh"], trellis=d2["trellis"], mcg=d2.get("mcg"), mul1=d2.get("mul1")))
        del exp_pieces

        blk.ffn = Exl3RoutedMoEFFN(blk.ffn, w1_list, w3_list, w2_list, args.swiglu_limit)
        blk.eval()
        layers.append(blk)
        if (l + 1) % 10 == 0:
            vram_gib = torch.cuda.memory_allocated(dev_l) / (1024 ** 3)
            print(f"  loaded layers {l-9:2d}..{l:2d} on {dev_l} (allocated={vram_gib:.2f} GiB, overlaid={len(overlaid)} dense mods)", flush=True)

    print(f"[live_1214] All 40 EXL3 layers + K6 head + 203 GB Engram ready in {time.time() - t0:.1f}s!", flush=True)

    def reset_caches():
        sa = model_mod.shared_attn
        for slot in ("compress_kv", "index_k", "topk_idxs", "candidates"):
            setattr(sa, slot, None)
        engram_hash.cache.zero_()
        for blk in layers:
            for _, buf in blk.named_buffers():
                if buf.dtype == torch.float32 and torch.isinf(buf).any():
                    buf.fill_(-torch.inf)
            attn = blk.attn
            if hasattr(attn, "window_kv_cache"):
                attn.window_kv_cache.zero_()
            if hasattr(attn, "compress_kv_cache"):
                attn.compress_kv_cache.zero_()
            comp = getattr(attn, "compressor", None)
            if comp is not None:
                if hasattr(comp, "kv_state"):
                    comp.kv_state.zero_()
                if hasattr(comp, "score_state"):
                    comp.score_state.fill_(-torch.inf)
            idxr = getattr(attn, "indexer", None)
            if idxr is not None and hasattr(idxr, "k_cache"):
                idxr.k_cache.zero_()

    @torch.inference_mode()
    def forward_step(input_ids_cpu: List[int], start_pos: int) -> int:
        torch.cuda.set_device(dev0)
        torch.set_default_device(dev0)
        inp = torch.tensor([input_ids_cpu], dtype=torch.long, device=dev0)
        ehashes = engram_hash(inp, start_pos, None)
        h = embed_w[inp].unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        pre_mix = model_mod.make_identity_pre_mix(h, args.hc_mult)
        sa = model_mod.shared_attn

        for l, blk in enumerate(layers):
            dl = layer_devs[l]
            if h.device != dl:
                torch.cuda.set_device(dl)
                torch.set_default_device(dl)
                h = h.to(dl)
                pre_mix = pre_mix.to(dl)
                for slot in ("compress_kv", "index_k", "topk_idxs", "candidates"):
                    sv = getattr(sa, slot, None)
                    if sv is not None and sv.device != dl:
                        setattr(sa, slot, sv.to(dl))
            if blk.engram is not None:
                eh_l = ehashes[:, :, blk.engram.layer_hash_index, :].to(dl)
                h = blk.engram(h, eh_l, None)
            h, pre_mix = blk(h, start_pos, pre_mix, None)

        torch.cuda.set_device(dev_last)
        torch.set_default_device(dev_last)
        h_last = layers[-1].hc_pre(h, pre_mix)[:, -1, :].float()
        x_norm = (h_last * torch.rsqrt(h_last.square().mean(-1, keepdim=True) + args.norm_eps) * norm_w).to(torch.float16).contiguous()
        logits = head_exl3.forward(x_norm, {}, out_dtype=torch.float32)
        return int(logits[0].argmax().item())

    def generate_chat(messages: List[dict], tools: List[dict] | None = None, thinking_mode: str = "chat", max_new_tokens: int = 384) -> dict:
        from encoding import encode_messages, parse_message_from_completion_text, tokenize_prompt

        reset_caches()
        import copy
        msgs_enc = copy.deepcopy(messages)
        if tools:
            if not msgs_enc or msgs_enc[0].get("role") != "system":
                msgs_enc.insert(0, {"role": "system", "content": ""})
            msgs_enc[0]["tools"] = tools
        prompt_str = encode_messages(msgs_enc, thinking_mode=thinking_mode)
        prompt_ids = tokenize_prompt(prompt_str, tokenizer)

        t_p0 = time.perf_counter()
        next_id = forward_step(prompt_ids, 0)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_p0

        gen_ids = [next_id]
        cur_pos = len(prompt_ids)
        eos_id = tokenizer.eos_token_id
        t_d0 = time.perf_counter()
        while next_id != eos_id and len(gen_ids) < max_new_tokens:
            next_id = forward_step([next_id], cur_pos)
            cur_pos += 1
            if next_id == eos_id:
                break
            gen_ids.append(next_id)
        torch.cuda.synchronize()
        decode_s = max(1e-6, time.perf_counter() - t_d0)
        decode_steps = cur_pos - len(prompt_ids)  # the step that returned EOS was timed too

        raw_text = tokenizer.decode(gen_ids if gen_ids[-1] == eos_id else gen_ids + [eos_id])
        clean_text = tokenizer.decode(gen_ids)
        parse_error = None
        try:
            parsed = parse_message_from_completion_text(raw_text, thinking_mode=thinking_mode)
        except (AssertionError, ValueError) as e:  # how the official parser rejects text: a wrong answer, not a crash
            parsed, parse_error = {"role": "assistant", "content": ""}, f"{type(e).__name__}: {e}"
            print(f"[live_1214] The official parser rejected the completion: {parse_error}", flush=True)
        return {
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "hit_eos": (next_id == eos_id or (len(gen_ids) == 1 and gen_ids[0] == eos_id)),
            "prefill_s": round(prefill_s, 3),
            "decode_tok_s": round(decode_steps / decode_s, 2) if decode_steps else None,
            "raw_completion": clean_text,
            "parsed_message": parsed,
            "parse_error": parse_error,
        }

    return generate_chat


def _tokens(r: dict) -> str:
    rate = r["decode_tok_s"]
    return f"{r['generated_tokens']} ({'no decode step' if rate is None else f'{rate} tok/s'})"


def _task1_math_thinking(generate_chat) -> dict:
    r1 = generate_chat(
        [{"role": "user", "content": "Find the exact sum of all positive integers n <= 100 such that n^2 + 1 is divisible by 5. Show your reasoning concisely and state the final integer clearly."}],
        thinking_mode="thinking",
        max_new_tokens=512,
    )
    ans1 = r1["parsed_message"].get("content", "")
    rc1 = r1["parsed_message"].get("reasoning_content", "")
    pass1 = bool(r1["hit_eos"] and rc1 and "2000" in ans1.replace(",", ""))
    print(f"Tokens: {_tokens(r1)} | hit_eos={r1['hit_eos']} | PASS={pass1}")
    print(f"[Thinking]: {rc1[:450]}..." if len(rc1) > 450 else f"[Thinking]: {rc1}")
    print(f"[Answer]:   {ans1}", flush=True)
    return {**r1, "passed": pass1}


def _task2_code_exec(generate_chat) -> dict:
    r2 = generate_chat(
        [{"role": "user", "content": "Write a self-contained Python function `min_meeting_rooms(intervals: list[tuple[int, int]]) -> int` that returns the minimum number of conference rooms required given half-open `[start, end)` intervals (so `(0, 10)` and `(10, 20)` can share 1 room), handling empty input and up to 100,000 intervals in O(N log N) time. Return only valid Python code inside a ```python block."}],
        thinking_mode="chat",
        max_new_tokens=384,
    )
    ans2 = r2["parsed_message"].get("content", r2["raw_completion"])
    m_code = re.search(r"```(?:python)?\s*(.*?)```", ans2, re.S)
    code_src = m_code.group(1) if m_code else ans2
    ns = {}
    pass2 = False
    exec_err = None
    try:
        exec(code_src, ns)
        fn = ns["min_meeting_rooms"]
        assert fn([]) == 0
        assert fn([(0, 10), (10, 20)]) == 1
        assert fn([(0, 30), (5, 10), (15, 20)]) == 2
        assert fn([(1, 5), (2, 6), (4, 8), (5, 9)]) == 3
        pass2 = True
    except (Exception, SystemExit) as e:
        exec_err = f"{type(e).__name__}: {e}"
    print(f"Tokens: {_tokens(r2)} | Live Unit Tests PASS={pass2} ({exec_err or '4/4 assertions OK'})")
    print(code_src.strip(), flush=True)
    return {**r2, "passed": pass2, "exec_error": exec_err}


def _tool_reply(call: dict) -> dict:
    """The canned tool message for one call. Raises ValueError when its arguments do not fit the tool."""
    fn_name = call.get("function", {}).get("name", "")
    args = call.get("function", {}).get("arguments", "{}")
    arg_obj = json.loads(args) if isinstance(args, str) else args
    if not isinstance(arg_obj, dict):
        raise ValueError(f"arguments are not a JSON object: {args}")
    if fn_name == "get_gpu_telemetry":
        h_arg = arg_obj.get("host", "")
        if not isinstance(h_arg, str):
            raise ValueError(f"host is not a string: {args}")
        payload = {"host": h_arg, "gpus": 4 if "0" in h_arg else 1, "temp_c": 30.8 if "0" in h_arg else 34.2, "status": "HEALTHY"}
    else:
        payload = {"ckpt_name": arg_obj.get("ckpt_name"), "bpw": 2.7944, "kld_mean": 0.01462, "top1": "96.43%", "manifest_entries": 98, "verified": True}
    tool_msg = {"role": "tool", "content": json.dumps(payload)}
    if "id" in call:
        tool_msg["tool_call_id"] = call["id"]
    if fn_name:
        tool_msg["name"] = fn_name
    return tool_msg


def _task3_parallel_tools(generate_chat) -> dict:
    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "get_gpu_telemetry",
                "description": "Read live GPU temperature, VRAM usage, and status for a cluster host.",
                "parameters": {
                    "type": "object",
                    "properties": {"host": {"type": "string", "description": "Cluster hostname"}},
                    "required": ["host"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_checkpoint_manifest",
                "description": "Look up bpw, KLD, and SHA-256 manifest status of a quantized checkpoint.",
                "parameters": {
                    "type": "object",
                    "properties": {"ckpt_name": {"type": "string"}},
                    "required": ["ckpt_name"],
                },
            },
        },
    ]
    msgs3 = [
        {
            "role": "user",
            "content": "Check GPU telemetry on both 'node-0' and 'node-1', and also look up the manifest status for checkpoint 'DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw'. Issue all needed tool calls in parallel in this turn.",
        }
    ]
    r3_t1 = generate_chat(msgs3, tools=tools_schema, thinking_mode="thinking", max_new_tokens=420)
    pm3 = r3_t1["parsed_message"]
    tcalls = pm3.get("tool_calls") or []
    print(f"Turn 1: {_tokens(r3_t1)} | tool_calls emitted = {len(tcalls)}")
    msgs3.append(pm3)
    malformed = []
    for tc in tcalls:
        print(f"  -> ToolCall: {tc}")
        try:
            msgs3.append(_tool_reply(tc))
        except ValueError as e:
            malformed.append(f"{type(e).__name__}: {e}")
            print(f"     malformed: {malformed[-1]}")

    r3_t2 = {"parsed_message": {"content": ""}, "hit_eos": False}
    if len(tcalls) >= 2 and not malformed:
        r3_t2 = generate_chat(msgs3, tools=tools_schema, thinking_mode="thinking", max_new_tokens=384)
    ans3 = r3_t2["parsed_message"].get("content", "")
    pass3 = bool(len(tcalls) == 3 and r3_t2.get("hit_eos") and ("0.01462" in ans3 or "96.43" in ans3) and ("30.8" in ans3 or "node-0" in ans3.lower()))
    print(f"Turn 2 Synthesis (PASS={pass3}):\n{ans3}", flush=True)
    return {"turn1": r3_t1, "turn2": r3_t2, "num_parallel_calls": len(tcalls), "malformed_calls": malformed, "passed": pass3}


def _task4_hebrew(generate_chat) -> dict:
    r4 = generate_chat(
        [{"role": "user", "content": "הסבר בעברית ברורה ומדויקת (ב-4 נקודות קצרות) מדוע קוונטיזציה אסימטרית בשכבות SwiGLU שבה down_proj מקבל ביט אחד יותר מ-gate_proj ו-up_proj משיגה שגיאה נמוכה יותר תחת אותו תקציב זיכרון."}],
        thinking_mode="chat",
        max_new_tokens=640,
    )
    ans4 = r4["parsed_message"].get("content", r4["raw_completion"])
    heb_chars = sum(1 for ch in ans4 if "\u0590" <= ch <= "\u05FF")
    pass4 = bool(r4["hit_eos"] and heb_chars >= 150)
    print(f"Tokens: {_tokens(r4)} | Hebrew chars={heb_chars} | PASS={pass4}\n{ans4}", flush=True)
    return {**r4, "hebrew_chars": heb_chars, "passed": pass4}


def _task5_cuda_debug(generate_chat) -> dict:
    r5 = generate_chat(
        [{"role": "user", "content": "Spot the severe GPU performance bug in this PyTorch CUDA loop and give the exact 2-line fix:\n```python\nfor s in range(steps - 1, -1, -1):\n    a = torch.arange(max(0, s - (Tn - 1)), min(Tk - 1, s) + 1, device='cuda')\n    c = s - a\n    out = kernel(W[a, c])\n    k_hi = int(a.max().item()) * 16 + 16\n    n_hi = int(c.max().item()) * 16 + 16\n    F[:k_hi, :n_hi].addmm_(L[a, :k_hi].T, out[:, :n_hi])\n```"}],
        thinking_mode="chat",
        max_new_tokens=350,
    )
    ans5 = r5["parsed_message"].get("content", r5["raw_completion"])
    pass5 = bool(r5["hit_eos"] and ("sync" in ans5.lower() or "stall" in ans5.lower() or "cpu" in ans5.lower()) and ".item()" in ans5)
    print(f"Tokens: {_tokens(r5)} | PASS={pass5}\n{ans5}", flush=True)
    return {**r5, "passed": pass5}


def _task6_strict_json(generate_chat) -> dict:
    r6 = generate_chat(
        [{"role": "user", "content": "Return ONLY a valid JSON object (no markdown code fences, no prose before or after) with exact keys \"architecture\", \"active_experts\", \"context_limit_tokens\", and \"key_advantage\", where \"context_limit_tokens\" is the integer 1048576 and \"key_advantage\" is a single sentence of at most 18 words."}],
        thinking_mode="chat",
        max_new_tokens=160,
    )
    ans6 = r6["parsed_message"].get("content", r6["raw_completion"]).strip()
    pass6 = False
    parsed_json6 = None
    try:
        parsed_json6 = json.loads(ans6)
        req_keys = {"architecture", "active_experts", "context_limit_tokens", "key_advantage"}
        pass6 = (
            set(parsed_json6.keys()) == req_keys
            and parsed_json6["context_limit_tokens"] == 1048576
            and len(str(parsed_json6["key_advantage"]).split()) <= 18
        )
    except Exception:
        pass6 = False
    print(f"Tokens: {_tokens(r6)} | Strict JSON PASS={pass6}\n{ans6}", flush=True)
    return {**r6, "parsed_json": parsed_json6, "passed": pass6}


def _task7_logic_thinking(generate_chat) -> dict:
    r7 = generate_chat(
        [{"role": "user", "content": "Three boxes A, B, C hold distinct prime numbers of coins summing to 30. Box A's label says 'Box B has more than 10 coins'. Box B's label says 'Box C has an even number of coins'. Exactly ONE of the two labels is true, and A < B < C. Find the exact triple (A, B, C)."}],
        thinking_mode="thinking",
        max_new_tokens=560,
    )
    ans7 = r7["parsed_message"].get("content", "")
    rc7 = r7["parsed_message"].get("reasoning_content", "")
    # Let's verify ground truth: primes summing to 30 must include 2 (since odd+odd+odd is odd != 30), and A < B < C => A = 2!
    # So C > B > 2 => C cannot be even (2 is the only even prime, and A=2 < C), so Box B's label ('C is even') is FALSE!
    # Since exactly ONE label is true, Box A's label ('B > 10') must be TRUE!
    # Primes (2, B, C) summing to 30 => B + C = 28 with 10 < B < C: only prime pair is B = 11, C = 17! (since 13+15 not prime).
    # Unique answer: (2, 11, 17)!
    norm7 = re.sub(r"\s+", "", ans7)
    pass7 = bool(r7["hit_eos"] and rc7 and ("(2,11,17)" in norm7 or ("2" in ans7 and "11" in ans7 and "17" in ans7)))
    print(f"Tokens: {_tokens(r7)} | hit_eos={r7['hit_eos']} | PASS={pass7}")
    print(f"[Answer]: {ans7}", flush=True)
    return {**r7, "passed": pass7}


TASKS = (
    ("task1_math_thinking", "Competition Math (Thinking Mode + RTAQ </think>)", _task1_math_thinking),
    ("task2_code_exec", "Python Algorithm Synthesis + Live Execution", _task2_code_exec),
    ("task3_parallel_tools", "1214 Parallel Tool Calling + Multi-Turn Synthesis", _task3_parallel_tools),
    ("task4_hebrew", "Multilingual Technical Hebrew", _task4_hebrew),
    ("task5_cuda_debug", "Systems / CUDA Sync-Stall Diagnosis", _task5_cuda_debug),
    ("task6_strict_json", "Strict Bare JSON Constraint", _task6_strict_json),
    ("task7_logic_thinking", "Multi-Constraint Deductive Logic (Thinking Mode)", _task7_logic_thinking),
)


def run_gauntlet(final_ckpt: str, ref_ckpt: str, quant_scripts_dir: str, out_json: str) -> Dict:
    """Run every task on one engine and rewrite `out_json` after each of them.

    Output the model got wrong only fails its task. An exception inside a task is recorded there as `error`, and the
    remaining tasks still use the loaded engine."""
    generate_chat = build_pp4_exl3_engine(final_ckpt, ref_ckpt, quant_scripts_dir, max_seq_len=4096)
    results: Dict[str, dict] = {}
    summary = {"checkpoint": final_ckpt, "passed_count": 0, "total_tasks": len(TASKS), "tasks": results}
    for i, (name, title, task) in enumerate(TASKS, 1):
        print(f"\n================ [TASK {i}/{len(TASKS)}] {title} ================", flush=True)
        try:
            results[name] = task(generate_chat)
        except Exception as e:
            traceback.print_exc()
            results[name] = {"passed": False, "error": f"{type(e).__name__}: {e}"}
        summary["passed_count"] = sum(1 for v in results.values() if v["passed"])
        if out_json:
            os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
            # JSON from the model can hold half of a surrogate pair, which UTF-8 cannot encode: keep it as its escape.
            with open(out_json + ".tmp", "w", encoding="utf-8", errors="backslashreplace") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            os.replace(out_json + ".tmp", out_json)
    print(f"\n================ LIVE GAUNTLET SUMMARY: {summary['passed_count']} / {len(TASKS)} TASKS PASSED ================", flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-ckpt", default=os.environ.get("DRINKME_DSV41_OUT_CKPT", "./checkpoints/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw"))
    ap.add_argument("--ref-ckpt", default=os.environ.get("DRINKME_DSV41_CKPT", "./models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--scripts", default=os.environ.get("DRINKME_DSV41_SCRIPTS", "./dsv41_quant"))
    ap.add_argument("--out", default="./runs/dsv41_1214/live_gauntlet_results.json")
    args = ap.parse_args(argv)

    from .gpu_lease import lease_gpu

    with contextlib.ExitStack() as stack:
        uuids = [stack.enter_context(lease_gpu(g)) for g in (0, 1, 2, 3)]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
        summary = run_gauntlet(args.final_ckpt, args.ref_ckpt, args.scripts, args.out)
    return 1 if any("error" in task for task in summary["tasks"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
