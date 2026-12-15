"""Turn a Memra warmed speed sweep into a drinkme block acceptance profile."""
import argparse
import hashlib
import json
from pathlib import Path

from drinkme.contracts import BlockAcceptance
from drinkme.doors import qwen4_dflash2, qwen4_tether


PINS = {
    "tether-v4": ("608e93b278412cdcc1c1660a747bbf073453b16c20d1f4119c6360f7115fdc3e",
                  "b7b418a7e3312b82abdd7658ea2e3990def4bbe8fe97de51f4347ac2530919f3"),
    "dflash2": ("50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
                "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
}


def require(condition, path, message):
    if not condition:
        raise ValueError(f"{path}: {message}")


def read(path):
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), [json.loads(line) for line in raw.splitlines()]


def check_residency(config, cfg, weight_bytes, path):
    """Legacy sweeps may predate telemetry. Never mix schemas within a sweep."""
    for key in ("mtp_loaded", "target_pool_bytes", "loaded_pool_bytes"):
        require((key in config) == (key in cfg), path, "mixed residency telemetry")
    require(cfg.get("mtp_loaded", False) is False, path, "unexpected MTP residency")
    if "target_pool_bytes" not in cfg and "loaded_pool_bytes" not in cfg:
        return
    require(all(isinstance(r.get(k), dict) for r in (config, cfg)
                for k in ("target_pool_bytes", "loaded_pool_bytes")), path,
            "incomplete pool telemetry")
    base = config.get("target_pool_bytes", {}).get("used")
    target = cfg.get("target_pool_bytes", {}).get("used")
    loaded = cfg.get("loaded_pool_bytes", {}).get("used")
    require(type(base) is int and base > 0 and type(target) is int and target == base,
            path, "target residency changed")
    require(type(loaded) is int and loaded - base == weight_bytes,
            path, "drafter residency disagrees with ledger")


def reconstruct(spec, limit, depth, path):
    """Derive counts from committed positions, including truncated final blocks."""
    require(not spec.get("adaptive") and not spec.get("cutoff") and not spec.get("fixed_cost"),
            path, "variable admission is not a fixed-depth measurement")
    pos = 1
    rounds = accepted = drafted = tail = 0
    hist = [0] * (depth + 1)
    widths = spec.get("block_widths")
    for end, _ in spec["round_wall_ms"]:
        n = min(depth, limit - pos - 1)
        require(type(end) is int and pos < end <= pos + n + 1, path, "invalid round boundary")
        if n:
            if widths is not None:
                require(rounds < len(widths) and widths[rounds] == [n, n], path,
                        "unexpected computed or admitted width")
            matches = end - pos - 1
            hist[matches] += 1
            rounds += 1
            accepted += matches
            drafted += n
        else:
            tail += 1
        pos = end
    require(widths is None or len(widths) == rounds, path, "inconsistent width trace")
    require(pos == limit and tail == spec.get("plain_steps", tail)
            and hist == spec.get("accept_hist", hist), path, "inconsistent generation trace")
    counts = dict(rounds=rounds, accepted=accepted, drafted=drafted)
    require(all(type(spec[k]) is int and spec[k] == v for k, v in counts.items()),
            path, "inconsistent proposal counters")
    return counts


def profile(root, inputs, model, drafter):
    """Require matching plain continuations and a single program across all depths."""
    workload, cases = read(inputs)
    draft = model.block_draft
    require(len({c["name"] for c in cases}) == len(cases), inputs, "duplicate case")
    timed = sum(c["kind"] == "speed" for c in cases)
    require(timed > 0, inputs, "no timed cases")
    baseline = root / "speed-k0.jsonl"
    plain_hash, (config, *plain) = read(baseline)
    meta = json.loads(baseline.with_suffix(".meta.json").read_text())
    require(config["depth"] == 0 and config["drafter"] == "none" and len(plain) == len(cases)
            and meta["inputs"] == workload, baseline, "wrong plain control or workload")
    program = root.parent / "program.sha256"
    recorded = {(Path(name).name, digest) for digest, name in
                (line.split(maxsplit=1) for line in program.read_text().splitlines())}
    weights, config_hash = PINS[drafter]
    require({("qwen4exp_ids", meta["binary"]), ("MANIFEST.sha256", meta["manifest"]),
             ("speed.jsonl", workload), ("model.safetensors", weights), ("config.json", config_hash)}
            <= recorded, program, "missing or inconsistent binary, target, workload or drafter")
    common = dict(model=model.id, source=draft.source, precision=draft.precision,
                  target_manifest_sha256=meta["manifest"], workload_sha256=workload)
    measurements = []
    tf32 = set()
    for path in sorted(root.glob("speed-k[0-9]*.jsonl")):
        if not path.stem.removeprefix("speed-k").isdigit():
            continue  # decoded text and metrics are not raw receipts
        depth = int(path.stem.removeprefix("speed-k"))
        require(depth < draft.block_rows and path.name == f"speed-k{depth}.jsonl", path, "invalid depth")
        digest, (cfg, *rows) = read(path)
        info = json.loads(path.with_suffix(".meta.json").read_text())
        require(all(info[k] == meta[k] for k in ("manifest", "inputs", "binary", "settings"))
                and ("tf32_override" in cfg) == ("tf32_override" in config)
                and all(cfg[k] == config[k] for k in ("chunk", "seams", "exl3_trunk_bf16",
                                                     "draft_width", "tokens_in_vocab")),
                path, "program changed")
        for source, key in ((cfg, "tf32_override"), (info["settings"], "NVIDIA_TF32_OVERRIDE")):
            if key in source:
                tf32.add(source[key])
        require(len(tf32) <= 1, path, "conflicting TF32 settings")
        check_residency(config, cfg, draft.device_weight_bytes if depth else 0, path)
        require(all(not row.get("compact") and not row.get("compact_rounds")
                    and not row.get("audit_head") for row in rows), path,
                "compact draft head is not a full-vocabulary measurement")
        if not depth:
            continue
        require(cfg["drafter"] == drafter and cfg["depth"] == depth, path, "wrong drafter or depth")
        if drafter == "dflash2":
            require(info["settings"]["MEMRA_DFLASH_PREC"] == draft.precision, path, "wrong precision")
        counts = dict(rounds=0, accepted=0, drafted=0)
        for case, ref, row in zip(cases, plain, rows, strict=True):
            require(row["name"] == case["name"] and row["kind"] == case["kind"]
                    and row["prompt"] == len(case["ids"]) and all(
                        row[k] == ref[k] for k in ("name", "kind", "prompt", "tokens", "processed", "stop")),
                    path, f"plain control mismatch: {case['name']}")
            if case["kind"] != "speed":
                continue
            require(row["processed"] == len(row["tokens"]) == case["limit"] and row["stop"] is None,
                    path, "expected a full generation budget")
            for key, value in reconstruct(row["spec"], case["limit"], depth, path).items():
                counts[key] += value
        measurement = dict(verify_tokens=depth + 1, **counts, receipt_sha256=digest)
        BlockAcceptance(**common, **measurement)
        measurements.append(measurement)
    require(measurements, root, "no block receipts")
    residency = {}
    if "target_pool_bytes" in config:
        residency.update(target_live_bytes=config["target_pool_bytes"]["used"],
                         draft_live_bytes=draft.device_weight_bytes)
    if "mtp_loaded" in config:
        residency["mtp_loaded"] = config["mtp_loaded"]
    return dict(**common, binary_sha256=meta["binary"], plain_sha256=plain_hash, timed_requests=timed,
                **residency,
                tf32_observed=list(tf32), chunk=config["chunk"], seams=config["seams"],
                exl3_trunk_bf16=config["exl3_trunk_bf16"], measurements=measurements)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sweep", type=Path, help="directory with speed-kN.jsonl and speed-kN.meta.json")
    p.add_argument("inputs", type=Path, help="original speed.jsonl")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--tether", action="store_true")
    group.add_argument("--dflash2", choices=["q4", "q8", "mixed", "bf16"])
    args = p.parse_args()
    model = qwen4_tether() if args.tether else qwen4_dflash2(args.dflash2)
    print(json.dumps(profile(args.sweep, args.inputs, model, "tether-v4" if args.tether else "dflash2"),
                     indent=2))
