"""Resumable single-GPU text teacher pass. Run with Myron on PYTHONPATH.

Set INKLING_WORK to local scratch (including the lock and KD states),
INKLING_DRIVE to durable storage for packed experts, and INKLING_DATA to the
Myron input directory. For an external mount set INKLING_MOUNT to its
mount point to refuse running when it is offline. INKLING_STATES can select
a dedicated fast directory instead of INKLING_WORK/states. Keep it through
handoff. A restart reuses the bound directory, including legacy drive slots.
"""

import errno
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from experiments.qwen_machine_code import pack_myron_shards_from_hidden as bridge

from .artifacts import sha
from .doors import MODELS
from .expert_shards import _sync, _sync_dir
from .inkling2 import Inkling2SmallConfig
from .replay_storage import replay_directory

SPEC = MODELS["inkling2-small"]
ROOT = Path(os.environ.get("INKLING_WORK", "inkling2-work")).expanduser().resolve()
DRIVE = Path(os.environ.get("INKLING_DRIVE", ROOT / "retained")).expanduser().resolve()
KD_TAG = "kd-exl3"
STATES: Path | None = None
RAW = ROOT / "raw"
DATA = Path(os.environ.get("INKLING_DATA", "inkling2_mc_data")).expanduser().resolve()
TRAIN = DATA / "teacher_kd_train.jsonl"
OUT = DATA / "teacher_shards_inkling2_small"
RECEIPT = DATA.parent / "inkling2_small_drinkme_receipt.json"
DONE = RECEIPT.with_name("inkling2_small_DONE.json")
DEVICE = torch.device("cuda:0")
VOCAB = 200058
CAL_BATCHES = 10
BATCH_ROWS = 4


def log(*args):
    print(time.strftime("%FT%T%z"), *args, flush=True)


def sync_dir(path):
    """Put the names in a directory on disk. Some network file systems have no such call and answer EINVAL."""
    try:
        _sync_dir(path)
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise


def dumps(obj):
    return json.dumps(obj, indent=2, allow_nan=False) + "\n"


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(dumps(obj))
    _sync(tmp)
    tmp.replace(path)
    sync_dir(path.parent)


def save(path, tensors, *, sync_name=True):
    """A file under its final name is complete, also after a power cut: a resumed run trusts what exists."""
    tmp = path.with_suffix(".tmp")
    save_file(tensors, str(tmp))
    _sync(tmp)
    tmp.replace(path)
    if sync_name:
        sync_dir(path.parent)


def response(r):
    if "gcc_ref_hex" in r:
        return f"<hex>{r['gcc_ref_hex']}</hex>"
    if "expected_probe_outputs" in r:
        probes = ", ".join(map(str, r["expected_probe_outputs"]))
        return f"<code>{r['ref_c']}</code>\n<outputs>{probes}</outputs>"
    if "gold_response" in r:
        return r["gold_response"]
    return "\\boxed{" + str(r["answer"]) + "}"


def read_rows(path):
    # Not str.splitlines(): it also cuts a row at a U+2028 or U+0085 inside a string.
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def batches():
    tok = AutoTokenizer.from_pretrained(SPEC.hf_repo, revision=SPEC.revision)
    files = sorted((DATA / "evals/dev_heldout").glob("*.jsonl"))
    rows = [r for p in files for r in read_rows(p)]
    train = read_rows(TRAIN)
    if {r["prompt"].strip() for r in train} & {r["prompt"].strip() for r in rows}:
        raise ValueError("Held-out prompt in KD/calibration")
    dev = [dict(prompt=r["prompt"], response=response(r), system="", is_replay=False) for r in rows]
    kd, ev = [
        bridge.prepare_myron_kd_token_batches(tok, rs, batch_size=BATCH_ROWS, max_length=1024) for rs in (train, dev)
    ]
    for group, count in [(kd, len(train)), (ev, len(rows))]:
        if sum(len(b.labels) for b in group) != count or any(
            not (b.labels[:, 1:] != -100).any(1).all() for b in group
        ):
            raise ValueError("Missing row or empty assistant mask")
    # Bind every restart to token order, labels, source contents and model revision.
    h = hashlib.sha256()
    for b in kd + ev:
        for t in (b.input_ids, b.labels, b.attention_mask):
            h.update(t.numpy().tobytes())
    info = dict(
        revision=SPEC.revision,
        tokens_sha256=h.hexdigest(),
        calibration_batches=CAL_BATCHES,
        files={p.name: sha(p) for p in [TRAIN, *files]},
        kd_rows=len(train),
        dev_rows=len(rows),
        kd_tokens=sum(b.input_ids[:, :-1].numel() for b in kd),
        kd_targets=sum(int((b.labels[:, 1:] != -100).sum()) for b in kd),
    )
    binding = ROOT / "inputs.json"
    if binding.exists() and json.loads(binding.read_text()) != info:
        raise RuntimeError("Inputs changed: use a fresh work directory")
    atomic(binding, info)
    log("inputs", info)
    return kd, ev


def fetch(name):
    if (RAW / name).is_file():
        return
    for attempt in range(6):
        try:
            log("download", name)
            hf_hub_download(SPEC.hf_repo, name, revision=SPEC.revision, local_dir=RAW)
            return
        except Exception as e:
            if attempt == 5:
                raise
            log("download retry", name, type(e).__name__)
            time.sleep(2**attempt)


def files_for(layer):
    index = json.loads((RAW / "model.safetensors.index.json").read_text())["weight_map"]
    return {v for k, v in index.items() if k.startswith(f"model.llm.layers.{layer}.")}


def ensure_layer(layer):
    for name in sorted(files_for(layer)):
        if not (RAW / name).exists() and (DRIVE / name).exists():
            restore(name)
        else:
            fetch(name)
    cfg = Inkling2SmallConfig(str(RAW))
    return cfg.text_model()


def bootstrap():
    global STATES
    if mount := os.getenv("INKLING_MOUNT"):
        base = Path(mount).expanduser().resolve()
        if not base.is_mount() or not DRIVE.is_relative_to(base):
            raise RuntimeError(f"Persistent drive {DRIVE} is not on the required mount {base}")
    DRIVE.mkdir(mode=0o700, exist_ok=True)
    STATES = replay_directory(ROOT, DRIVE, os.getenv("INKLING_STATES"))
    log("KD replay storage", STATES, "free GiB", shutil.disk_usage(STATES).free >> 30)
    (DRIVE / "packed").mkdir(exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model.safetensors.index.json"):
        fetch(name)
    # Keep only shared tensors after the embedding and output shards rotate out.
    shared = ROOT / "shared.safetensors"
    if not shared.exists():
        from safetensors import safe_open

        index = json.loads((RAW / "model.safetensors.index.json").read_text())["weight_map"]
        keys = {k: v for k, v in index.items() if k.startswith("model.llm.") and ".layers." not in k}
        tensors = {}
        for name in sorted(set(keys.values())):
            fetch(name)
            with safe_open(RAW / name, framework="pt") as f:
                tensors.update({k: f.get_tensor(k) for k, v in keys.items() if v == name})
        save(shared, tensors)


def transfer(src, dst, digest):
    """Cross-filesystem move. Publish only after read-back and retain the source on failure."""
    tmp = dst.with_suffix(".partial")
    if not dst.exists():
        if shutil.disk_usage(dst.parent).free < src.stat().st_size + 2**30:
            raise OSError(f"Insufficient space for {dst}")
        shutil.copyfile(src, tmp)
        if sha(tmp) != digest:
            raise IOError(f"Copy mismatch: {dst}")
        _sync(tmp)
        tmp.replace(dst)
    elif sha(dst) != digest:
        raise IOError(f"Conflicting file: {dst}")
    else:
        _sync(dst)  # a run that was killed may have copied it just now
    # Until here the source is the only copy that survives a power cut.
    sync_dir(dst.parent)
    src.unlink()


def raw_digest(name):
    meta = RAW / ".cache/huggingface/download" / (name + ".metadata")
    revision, digest, *_ = meta.read_text().splitlines()
    if revision != SPEC.revision or len(digest) != 64:
        raise ValueError(f"Unpinned shard {name}")
    return digest


def restore(name):
    transfer(DRIVE / name, RAW / name, raw_digest(name))


def close_layer(layer):
    if not (ROOT / "shared.safetensors").exists():
        raise RuntimeError("Missing shared text tensors")
    for name in files_for(layer) - files_for(layer + 1):
        src = RAW / name
        if not src.exists():
            continue
        if any(name in files_for(i) for i in range(layer + 2, SPEC.num_layers)):
            transfer(src, DRIVE / name, raw_digest(name))
        else:
            src.unlink()


def load_model(layer):
    model = ensure_layer(layer)
    model.config.stc.add_tensor_files(str(ROOT / "shared.safetensors"), warn_if_override=False)
    return model


def slot_path(tag, idx, slot):
    root = STATES if tag == KD_TAG else ROOT
    if root is None:
        raise RuntimeError("Bootstrap KD replay storage before accessing slots")
    return root / f"{tag}-{idx:04d}-{slot}.safetensors"


def read_state(model, tag, batch, layer):
    ids = batch.input_ids[:, :-1].contiguous().to(DEVICE)
    if not layer:
        x = ids
        for mod in model.modules[:3]:
            x = mod.forward(x, {})
        return x
    # Only nine slots are live. ExLlama's two optional loop message slots are unused.
    x = torch.zeros((*ids.shape, 9, SPEC.hidden_size), dtype=torch.float, device=DEVICE)
    for j in range(1 + (layer + 5) // 6):
        slot = f"b{j}" if j else f"s{layer}"
        x[:, :, j] = load_file(slot_path(tag, batch.batch_index, slot), device="cuda:0")["x"]
    return x


def write_state(tag, idx, layer, x):
    state = x[:, :, 0].half().contiguous()
    if not torch.isfinite(state).all():
        raise FloatingPointError(f"{tag} L{layer} batch {idx}")
    if layer % 6 == 0:
        j = 1 + layer // 6
        save(slot_path(tag, idx, f"b{j}"), {"x": x[:, :, j].half().contiguous().cpu()})
    # advance() syncs the names of these once, after the last batch.
    save(slot_path(tag, idx, f"s{layer + 1}"), {"x": state.cpu()}, sync_name=False)


def prepare_sites(mod):
    # The loop model's fused CUDA mix supports at most eight sources. Small
    # has eight saved blocks PLUS the running state at sites in L42..47.
    for site in (mod.attn_hc, mod.mlp_hc):
        if len(site.src_slots) > 8:
            site.use_kernels = False


def capture_calibration(model, layer, group):
    """Use only EXL3 prefix states, then the current unquantized attention and router."""
    mod = model.modules[3 + layer]
    prepare_sites(mod)
    cal = []
    for b in group[:CAL_BATCHES]:
        x = read_state(model, KD_TAG, b, layer)
        post, comb, y, _ = mod.attn_hc.mix_norm(x, {}, None)
        z = mod.attn.forward(y, {})
        x = mod.attn_hc.apply_(x, z, post, comb, {})
        _, _, y, _ = mod.mlp_hc.mix_norm(x, {}, None)
        y = y.reshape(-1, SPEC.hidden_size)
        sel, w = mod.mlp.routing_fn(len(y), mod.mlp.routing_cfg, y, {})
        mask = b.attention_mask[:, :-1].reshape(-1).bool().to(DEVICE)
        cal.append((y[mask].cpu(), sel[mask].cpu(), w[mask].cpu()))
    tensors = {k: torch.cat(v) for k, v in zip(("x", "sel", "w"), zip(*cal, strict=True), strict=True)}
    path = ROOT / f"cal-{layer}.safetensors"
    if layer == 0 and path.exists():
        ref = load_file(path)
        if not all(torch.equal(ref[k], t) for k, t in tensors.items()):
            raise RuntimeError("Embedding-prefix calibration mismatch")
        log("identical embedding-prefix calibration", sha(path))
    else:
        save(path, tensors)
    return sha(path)


def advance(model, layer, tag, group):
    start = time.monotonic()
    mod = model.modules[3 + layer]
    prepare_sites(mod)
    if tag == KD_TAG and not mod.mlp.is_quantized:
        raise RuntimeError("KD requires reloaded EXL3")
    for b in group:
        idx = b.batch_index
        if slot_path(tag, idx, f"s{layer + 1}").exists():
            continue
        x = read_state(model, tag, b, layer)
        x = mod.forward(x, {})
        write_state(tag, idx, layer, x)
        if idx % 64 == 0:
            log(tag, layer, idx, "elapsed", round(time.monotonic() - start, 2))
    if group:
        # On disk before the record of this layer, after which the states before the layer are deleted.
        sync_dir(slot_path(tag, group[0].batch_index, f"s{layer + 1}").parent)


def retire_states(tag, group, layer):
    if layer:
        for b in group:
            slot_path(tag, b.batch_index, f"s{layer}").unlink(missing_ok=True)


@torch.inference_mode()
def natural(layer, kd, ev):
    start = time.monotonic()
    model = load_model(layer)
    if layer == 0:
        for mod in model.modules[:3]:
            mod.load(DEVICE)
    mod = model.modules[3 + layer]
    mod.load(DEVICE)
    log("loaded", mod.key, "allocated GiB", round(torch.cuda.memory_allocated() / 2**30, 2))
    advance(model, layer, "nat", ev)
    cal_sha = capture_calibration(model, layer, kd)
    mod.unload()
    model.config.stc.close()
    elapsed = time.monotonic() - start
    atomic(
        ROOT / f"natural-{layer}.json",
        dict(
            layer=layer,
            seconds=elapsed,
            inputs=sha(ROOT / "inputs.json"),
            calibration_sha256=cal_sha,
            prefix=KD_TAG,
        ),
    )
    retire_states("nat", ev, layer)
    log("natural complete", layer, elapsed, "free GiB", shutil.disk_usage(ROOT).free >> 30)
