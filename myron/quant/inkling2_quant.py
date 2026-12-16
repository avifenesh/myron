"""Layer-local quantization, reload and held-out replay for Inkling-2-Small."""

import gc
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import torch
from safetensors.torch import load_file

from .artifacts import VerificationWindow
from .doors import DOORS
from .inkling2_records import packed_layer
from .inkling2_stream import (
    DEVICE,
    DRIVE,
    KD_TAG,
    ROOT,
    SPEC,
    advance,
    atomic,
    batches,
    bootstrap,
    fetch,
    files_for,
    close_layer,
    load_model,
    log,
    natural,
    retire_states,
    save,
    sha,
    slot_path,
    transfer,
)
from .ledger import evaluate_recipe
from .sauce_encoder import encode_swiglu_expert_batch_sauce, encode_swiglu_expert_sauce, swiglu
from .solver import RecursiveQuantSolver


def calibration(layer):
    data = load_file(ROOT / f"cal-{layer}.safetensors", device="cuda:0")
    x, sel, gates = data["x"], data["sel"], data["w"].float()
    rng = torch.Generator(device=DEVICE).manual_seed(301 + layer)
    prior = x[torch.randperm(len(x), generator=rng, device=DEVICE)[:2048]]
    order = sel.flatten().argsort(stable=True)
    counts = sel.flatten().bincount(minlength=384).tolist()
    xs = x[order // 8].split(counts)
    gs = gates.flatten()[order].split(counts)
    common = dict(
        tok_weights=None,
        x_prior=prior,
        H_all_prior_mean=x.float().T @ x.float() / len(x),
        mean_g2_layer=gates.square().mean().item(),
        k_gu=4,
        k_d=4,
        limit=0.0,
        tau=128.0,
        work_dir=str(ROOT),
        activation="inkling2",
    )
    return xs, gs, common


def weights(mlp, i, end):
    return [
        torch.stack([m.inner.get_weight_tensor().T for m in ms[i:end]])
        for ms in (mlp.gates, mlp.ups, mlp.downs)
    ]


@torch.inference_mode()
def benchmark(size=32):
    from exllamav3.modules.quant.exl3 import LinearEXL3

    if not (ROOT / "cal-0.safetensors").exists():
        bootstrap()
        natural(0, *batches())
        gc.collect()
        torch.cuda.empty_cache()
    model = load_model(0)
    mlp = model.modules[3].mlp
    mlp.load(DEVICE)
    xs, gs, common = calibration(0)
    w = weights(mlp, 0, size)
    torch.cuda.synchronize()
    t = time.monotonic()
    one = encode_swiglu_expert_sauce(*(v[0].float() for v in w), xs[0], gs[0], seed=123, **common)
    torch.cuda.synchronize()
    single = time.monotonic() - t
    log("single", single)
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    many = encode_swiglu_expert_batch_sauce(*w, xs[:size], gs[:size], seed=123, **common)
    torch.cuda.synchronize()
    seconds = time.monotonic() - t
    result = dict(
        batch=size,
        single_s=single,
        batch_s=seconds,
        ms_per_expert=1000 * seconds / size,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    log(result)
    x = common["x_prior"][:512].float()

    def forward(a, c, d):
        return swiglu(x @ a.T, x @ c.T, activation="inkling2") @ d.T

    def error(a, b):
        return ((a - b).square().sum() / a.square().sum()).item()

    target = forward(*(a[0].float() for a in w))
    for label, td in [("single", one), ("batched", many[0])]:
        decoded = [
            LinearEXL3(None, a.shape[2], a.shape[1], **td[key]).get_weight_tensor().T.float()
            for key, a in zip(("w1", "w3", "w2"), w)
        ]
        result[label + "_weight_nmse"] = [error(a[0].float(), b) for a, b in zip(w, decoded)]
        result[label + "_output_nmse"] = error(target, forward(*decoded))
    log(result)
    if not 0 < result["batched_output_nmse"] < 1.25 * result["single_output_nmse"]:
        raise ValueError("Batched expert failed the decoded-output parity check")
    mlp.unload()
    model.config.stc.close()
    atomic(ROOT / "benchmark.json", result)


def plan():
    # This is the capacity target for the compressed weights, separate from
    # the single physical GPU used for layer-at-a-time conversion.
    door = replace(
        DOORS["4x-pro6000-tp4"],
        expert_granularity="per_layer_2d",
        context_tokens=1024,
        kv_pool_gib_per_rank=1.0,
        verify_tokens=1,
    )
    solver = RecursiveQuantSolver(door, SPEC)
    result = solver.solve(max_rounds=1)
    base = next(r for r, _ in result.all_evaluated if r.name.startswith("ctrl_uniform_1d_4.00"))
    rec = replace(
        base,
        name="inkling2-sauce-4bit-native-dense",
        dense_k=16,
        head_k=16,
        offload_embed_host=False,
        encoder_sauce="swiglu_2hess_gptaq",
    )
    ledger = evaluate_recipe(rec, door, SPEC)
    if not ledger.feasible or any(
        set(ks) != {4} for mapping in (rec.per_layer_k, rec.per_layer_k_down) for ks in mapping.values()
    ):
        raise RuntimeError(ledger)
    return dict(
        door=asdict(door),
        search=[asdict(r) for r in result.rounds],
        recommended_proxy=result.recommended[0].name,
        executed=asdict(ledger),
        k_gu=4,
        k_d=4,
        dense_bits=16,
        input_sha256=sha(ROOT / "inputs.json"),
    )


def encode_chunk(mlp, layer, first, end, xs, gs, common):
    w = weights(mlp, first, end)
    seed = 123 + 3 * (layer * SPEC.num_routed_experts + first)
    result = encode_swiglu_expert_batch_sauce(*w, xs[first:end], gs[first:end], seed=seed, **common)
    flat = {}
    for i, expert in enumerate(result, first):
        for key, linears in zip(("w1", "w3", "w2"), (mlp.gates, mlp.ups, mlp.downs)):
            for name, t in expert[key].items():
                flat[f"{linears[i].key}.{name}"] = t.contiguous().cpu()
    if any(not torch.isfinite(t).all() for t in flat.values() if t.is_floating_point()):
        raise FloatingPointError(f"Nonfinite scales L{layer} expert {first}")
    return flat


def fixed_parameters(stc, layer):
    prefix = f"model.llm.layers.{layer}."
    return sum(
        math.prod(stc.file_headers[file][key]["shape"])
        for key, file in stc.tensor_file_map.items()
        if (key.startswith(prefix) and ".experts." not in key)
        or (layer == 0 and key.startswith("model.llm.") and ".layers." not in key)
    )


def replay_stats(layer, ev):
    """Compare the running residual slot on non-padding dev tokens only."""
    sums = torch.zeros(3, dtype=torch.float64)
    count = 0
    for b in ev:
        mask = b.attention_mask[:, 1:].bool()
        q = load_file(slot_path("quant", b.batch_index, f"s{layer + 1}"))["x"][mask].float()
        count += q.numel()
        sums[0] += q.square().sum(dtype=torch.float64)
        p = slot_path("nat", b.batch_index, f"s{layer + 1}")
        if p.exists():
            a = load_file(p)["x"][mask].float()
            sums[1] += a.square().sum(dtype=torch.float64)
            sums[2] += (a - q).square().sum(dtype=torch.float64)
    stats = dict(tokens=count // SPEC.hidden_size, quant_rms=math.sqrt(sums[0].item() / count))
    if sums[1] > 0:
        stats.update(natural_rms=math.sqrt(sums[1].item() / count), nmse=(sums[2] / sums[1]).item())
    return stats


@torch.inference_mode()
def quantized(layer, kd, ev, size):
    start = time.monotonic()
    model = load_model(layer)
    block = model.modules[3 + layer]
    mlp = block.mlp
    mlp.load(DEVICE)
    xs, gs, common = calibration(layer)
    nat = json.loads((ROOT / f"natural-{layer}.json").read_text())
    if nat["prefix"] != KD_TAG or nat["calibration_sha256"] != sha(ROOT / f"cal-{layer}.safetensors"):
        raise RuntimeError("Calibration provenance mismatch")
    source = "NVFP4" if model.config.stc.has_tensor(mlp.key + ".experts.w13_weight_amax") else "MXFP8"
    if (source == "NVFP4") != (layer < 40):
        raise ValueError((layer, source))
    fixed = fixed_parameters(model.config.stc, layer)
    torch.cuda.reset_peak_memory_stats()
    first, records = 0, []
    while first < SPEC.num_routed_experts:
        stem = ROOT / f"exl-{layer}-{first}"
        meta, path = stem.with_suffix(".json"), stem.with_suffix(".safetensors")
        if meta.exists() and path.exists():
            stat = json.loads(meta.read_text())
            if stat["sha256"] != sha(path) or stat["plan"] != sha(ROOT / "plan.json"):
                raise RuntimeError(f"Resume mismatch {path}")
            if stat["calibration_sha256"] != nat["calibration_sha256"] or stat["prefix"] != KD_TAG:
                raise RuntimeError(f"Calibration mismatch {path}")
            if not first == stat["first"] < stat["end"] <= SPEC.num_routed_experts:
                raise ValueError(f"Invalid batch bounds {meta}")
            log("resuming checked batch", layer, first)
        else:
            end = min(first + size, SPEC.num_routed_experts)
            t = time.monotonic()
            try:
                tensors = encode_chunk(mlp, layer, first, end, xs, gs, common)
            except torch.OutOfMemoryError:
                if size == 1:
                    raise
                size //= 2
                log("retry batch", size)
                continue
            elapsed = time.monotonic() - t
            save(path, tensors)
            stat = dict(
                first=first,
                end=end,
                encode_s=elapsed,
                plan=sha(ROOT / "plan.json"),
                calibration_sha256=nat["calibration_sha256"],
                prefix=KD_TAG,
                nbytes=sum(t.nbytes for t in tensors.values()),
                sha256=sha(path),
            )
            del tensors
            atomic(meta, stat)
            log(
                "EXL3",
                layer,
                end,
                source,
                round(1000 * elapsed / (end - first), 1),
                "ms/expert",
                "peak GiB",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
        records.append(stat)
        first = stat["end"]
        model.config.stc.add_tensor_files(str(path))
    mlp.unload()
    del xs, gs, common
    if layer == 0:
        for mod in model.modules[:3]:
            mod.load(DEVICE)
    block.load(DEVICE)
    if not mlp.is_quantized or not all(m.quant_type == "exl3" for m in mlp.gates + mlp.ups + mlp.downs):
        raise RuntimeError("Incomplete EXL3 reload")
    replay_start = time.monotonic()
    advance(model, layer, "quant", ev)
    log("EXL3 KD replay", layer, len(kd))
    advance(model, layer, KD_TAG, kd)
    replay_seconds = time.monotonic() - replay_start
    replay = replay_stats(layer, ev)
    block.unload()
    model.config.stc.close()
    record = dict(
        layer=layer,
        source=source,
        experts=first,
        fixed_parameters=fixed,
        batches=records,
        encode_s=sum(r["encode_s"] for r in records),
        nbytes=sum(r["nbytes"] for r in records),
        wall_s=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
        replay_s=replay_seconds,
        replay=replay,
        kd_teacher=KD_TAG,
        kd_batches=len(kd),
        kd_tokens=sum(b.input_ids[:, :-1].numel() for b in kd),
        calibration_sha256=nat["calibration_sha256"],
    )
    atomic(ROOT / f"quant-{layer}.json", record)
    log("quant complete", layer, record["encode_s"], "seconds")


def retire(layer, kd, ev, window):
    q = json.loads(window.bind(ROOT / f"quant-{layer}.json"))
    nat = json.loads(window.bind(ROOT / f"natural-{layer}.json"))
    files = packed_layer(
        DRIVE / "packed", layer, q, nat, experts=SPEC.num_routed_experts, batches=len(kd),
        tokens=sum(b.input_ids[:, :-1].numel() for b in kd), teacher=KD_TAG,
        plan_sha=sha(ROOT / "plan.json"), inputs_sha=sha(ROOT / "inputs.json"),
    )
    for dst, r in files:
        p = ROOT / dst.name
        if p.exists():
            transfer(p, dst, r["sha256"])
        elif not dst.exists():
            raise RuntimeError(f"Missing packed file {dst}")
    window.submit(files)
    retire_states("quant", ev, layer)
    retire_states(KD_TAG, kd, layer)
    (ROOT / f"cal-{layer}.safetensors").unlink(missing_ok=True)
    close_layer(layer)


def run(size):
    from .inkling2_receipt import finish

    if size <= 0:
        raise ValueError("Batch size must be positive")
    bootstrap()
    kd, ev = batches()
    recipe = plan()
    p = ROOT / "plan.json"
    if p.exists() and json.loads(p.read_text()) != json.loads(json.dumps(recipe)):
        raise RuntimeError("Plan changed")
    atomic(p, recipe)
    if not (ROOT / "benchmark.json").exists():
        benchmark(size)
        gc.collect()
        torch.cuda.empty_cache()
    log("plan", recipe["executed"])
    with VerificationWindow() as window, ThreadPoolExecutor(max_workers=1) as pool:
        for name in ("inputs.json", "plan.json", "benchmark.json", "raw/config.json", "raw/model.safetensors.index.json"):
            window.bind(ROOT / name)
        for layer in range(SPEC.num_layers):
            if (ROOT / f"quant-{layer}.json").exists():
                retire(layer, kd, ev, window)
                continue
            if not (ROOT / f"natural-{layer}.json").exists():
                natural(layer, kd, ev)
            gc.collect()
            torch.cuda.empty_cache()
            # Only one competing download; reserve a full layer and next running state.
            upcoming = sorted(files_for(layer + 1) - files_for(layer))
            future = None
            if upcoming and not (DRIVE / upcoming[0]).exists() and shutil.disk_usage(ROOT).free > 42 * 2**30:
                future = pool.submit(fetch, upcoming[0])
            quantized(layer, kd, ev, size)
            retire(layer, kd, ev, window)
            gc.collect()
            torch.cuda.empty_cache()
            if future:
                future.result()
        finish(kd, ev, window)


if __name__ == "__main__":
    import argparse
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.benchmark:
            benchmark(args.batch)
        else:
            run(args.batch)
