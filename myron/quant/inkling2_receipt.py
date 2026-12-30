"""Full-vocabulary evaluation, EXL3 teacher packing and verified handoff.

The shards go to INKLING_DATA/teacher_shards_inkling2_small. The receipt and the completion marker,
inkling2_small_DONE.json, go beside INKLING_DATA: a reader refuses a shard directory with a file that its manifest does
not list.
"""

import hashlib
import json
import math
import time

import numpy as np
import torch
from myron.contracts.data_governance import stamp_topk_shard_hashes, verify_topk_shard_dir
from myron.contracts.library_bridge import training_blocked
from myron.contracts.shard_format import load_topk_shard, unpack_topk_logits
from myron.data import load_offline_topk_batches

from .artifacts import FileIdentities, VerificationWindow, verify_files
from .expert_shards import _sync
from .inkling2 import Inkling2SmallConfig
from .inkling2_records import check_source, packed_layer, publish_verified
from .inkling2_stream import (
    BATCH_ROWS,
    DEVICE,
    DONE,
    DRIVE,
    KD_TAG,
    OUT,
    RAW,
    RECEIPT,
    ROOT,
    SPEC,
    VOCAB,
    atomic,
    bridge,
    dumps,
    files_for,
    log,
    read_state,
    sha,
    sync_dir,
)
from .inkling2_verify import MIX_FALLBACK, shards_digest

MARKED = (
    f"{OUT} was marked by `myron data mark`, and this export would replace its shards. Move the directory away, or "
    "delete its MANIFEST.json and mark it again after the export"
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_tail():
    cfg = Inkling2SmallConfig(str(RAW))
    cfg.stc.add_tensor_files(str(ROOT / "shared.safetensors"), warn_if_override=False)
    model = cfg.text_model()
    check(cfg.unpadded_vocab_size == VOCAB and cfg.final_logit_softcapping == 30.0, "Head mismatch")
    for mod in model.modules[-3:]:
        mod.load(DEVICE)
    return model


def hidden(model, tag, batch):
    x = read_state(model, tag, batch, SPEC.num_layers)
    # Nine sources exceed the loop model's eight-source CUDA specialization.
    site, norm = model.modules[-3:-1]
    mixed = site._mix(site._sources(x), site.queries)[:, :, 0]
    return norm.forward(mixed.contiguous(), {}).contiguous()


def logits(model, x):
    # ExLlama applies the single final softcap in Linear.forward, after FP32 GEMM.
    return model.modules[-1].forward(x, {}, out_dtype=torch.float)[..., :VOCAB]


def totals(z, zq, labels):
    """Sum KL(P||Q), top-1 hits, top-128 intersection and both assistant losses."""
    p, q = z.double().log_softmax(-1), zq.double().log_softmax(-1)
    kl = (p.exp() * (p - q)).sum()
    a, b = z.topk(128).indices, zq.topk(128).indices
    hits = (a[:, 0] == b[:, 0]).sum()
    overlap = (a[:, :, None] == b[:, None, :]).any(-1).sum()
    mask = labels != -100
    idx = labels[mask]
    return torch.stack((kl, hits, overlap, -p[mask, idx].sum(), -q[mask, idx].sum(), mask.sum()))


def evaluate(model, ev):
    sums = torch.zeros(6, dtype=torch.double, device=DEVICE)
    n = 0
    for b in ev:
        mask = b.attention_mask[:, 1:].bool().to(DEVICE)
        label = b.labels[:, 1:].to(DEVICE)[mask]
        nat = hidden(model, "nat", b)[mask]
        quant = hidden(model, "quant", b)[mask]
        for start in range(0, len(nat), 128):
            sl = slice(start, start + 128)
            sums += totals(logits(model, nat[sl]), logits(model, quant[sl]), label[sl])
        n += len(nat)
    kl, hits, overlap, nll, nllq, m = sums.tolist()
    check(m > 0 and n >= m, "No assistant targets")
    return dict(
        tokens=n,
        assistant_tokens=int(m),
        kl_nats=kl / n,
        top1_agreement=hits / n,
        top128_overlap=overlap / (128 * n),
        assistant_nll_nats=nll / m,
        quantized_assistant_nll_nats=nllq / m,
        assistant_nll_delta_nats=(nllq - nll) / m,
    )


def evidence(metrics, window: VerificationWindow | None = None):
    plan_bytes = (ROOT / "plan.json").read_bytes()
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    plan = json.loads(plan_bytes)
    input_bytes = (ROOT / "inputs.json").read_bytes()
    check(hashlib.sha256(input_bytes).hexdigest() == plan["input_sha256"], "Input binding")
    inputs = json.loads(input_bytes)
    layers = []
    packed = []
    for i in range(SPEC.num_layers):
        nat = json.loads((ROOT / f"natural-{i}.json").read_text())
        q = json.loads((ROOT / f"quant-{i}.json").read_text())
        packed.extend(
            packed_layer(
                DRIVE / "packed", i, q, nat, experts=SPEC.num_routed_experts,
                batches=math.ceil(inputs["kd_rows"] / BATCH_ROWS), tokens=inputs["kd_tokens"], teacher=KD_TAG,
                plan_sha=plan_sha, inputs_sha=plan["input_sha256"],
            )
        )
        q["natural_s"] = nat["seconds"]
        q["source_files"] = sorted(files_for(i))
        q["ordered_batch_digest_sha256"] = hashlib.sha256(
            b"".join(bytes.fromhex(r["sha256"]) for r in q["batches"])
        ).hexdigest()
        check(
            q["replay"]["tokens"] == metrics["tokens"] and math.isfinite(q["replay"]["nmse"]),
            f"Invalid replay evidence {i}",
        )
        layers.append(q)
    start = time.monotonic()
    proofs = window.finish(packed) if window is not None else verify_files(packed)
    for (_, batch), proof in zip(packed, proofs, strict=True):
        batch.update(proof)
    check(sha(ROOT / "plan.json") == plan_sha, "Plan changed during verification")
    check(sha(ROOT / "inputs.json") == plan["input_sha256"], "Inputs changed during verification")
    log("packed SHA-256 final wait" if window is not None else "packed SHA-256",
        len(proofs), "files", sum(p["file_bytes"] for p in proofs),
        "bytes", round(time.monotonic() - start, 3), "seconds")
    if window is not None:
        log("packed SHA-256 producer wait", round(window.backpressure_s, 3),
            "seconds, peak pending", window.peak_pending)
    fixed = sum(l["fixed_parameters"] for l in layers)
    routed_bytes = sum(l["nbytes"] for l in layers)
    seconds = sum(l["encode_s"] for l in layers)
    check_source(plan, RAW)
    return dict(
        model=SPEC.hf_repo,
        revision=SPEC.revision,
        inputs=inputs,
        plan=plan,
        layers=layers,
        mode="streaming_evaluation",
        full_checkpoint_retained=False,
        artifact_policy="Packed expert files retained privately; no standalone full checkpoint",
        source_index_sha256=plan["source_index_sha256"],
        source_config_sha256=plan["source_config_sha256"],
        precision=dict(
            routed="W1/W3/W2 EXL3 K=4 mul1, fp16 suh/svh",
            activation="inkling2",
            fixed="native dense, router, norm, embedding and head",
            vision=False,
            mtp=False,
        ),
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        benchmark=json.loads((ROOT / "benchmark.json").read_text()),
        expert_count=SPEC.total_routed_experts,
        encode_seconds=seconds,
        experts_per_second=SPEC.total_routed_experts / seconds,
        routed_parameters=SPEC.total_routed_params,
        fixed_parameters=fixed,
        routed_payload_bytes=routed_bytes,
        routed_bpw=8 * routed_bytes / SPEC.total_routed_params,
        bpw=(8 * routed_bytes + 16 * fixed) / (SPEC.total_routed_params + fixed),
        bpw_basis="trellis, fp16 scales, mul1 markers; 16-bit fixed text weights; no headers",
        teacher="drinkme EXL3, fp16 inter-layer residual slots, fp32 head",
        kd_teacher=KD_TAG,
        kd_shifted_positions=inputs["kd_tokens"],
        kd_assistant_targets=inputs["kd_targets"],
        mix_fallback=MIX_FALLBACK,
        natural_use="dev reference only",
        evaluation=f"{inputs['dev_rows']} dev references; KL(natural || EXL3) over all nonpad next tokens; "
        "assistant delta = EXL3 minus natural; top128 overlap fraction",
        unpadded_vocab_size=VOCAB,
        logit_softcap=30.0,
        **metrics,
    )


def check_output(kd):
    """Refuse at the start of a run a shard directory that could not be stamped or read at its end."""
    if training_blocked(OUT):
        raise RuntimeError(
            f"{OUT} or a directory above it is sealed, held out or marked NEVER-TRAIN, so nothing could train on its "
            "shards. Move it away, or set INKLING_DATA to another directory"
        )
    if not OUT.is_dir():
        return
    ours = {f"batch_{b.batch_index:04d}{end}" for b in kd for end in (".safetensors", "_meta.npz")}
    stray = sorted(
        p.name
        for p in OUT.iterdir()
        if not p.name.startswith(".")
        and (p.is_symlink() or not p.is_file() or (p.suffix in (".safetensors", ".npz") and p.name not in ours))
    )
    if stray:
        raise RuntimeError(f"Move these out of {OUT} first, they are not part of this export: {', '.join(stray[:5])}")
    if (OUT / "MANIFEST.json").exists() and not all((ROOT / f"packed-{b.batch_index}.json").exists() for b in kd):
        raise RuntimeError(MARKED)


def teacher_metadata(receipt_sha256):
    return dict(
        model=SPEC.hf_repo,
        revision=SPEC.revision,
        source=KD_TAG,
        inputs_sha256=sha(ROOT / "inputs.json"),
        receipt_sha256=receipt_sha256,
    )


def packed_records(kd, receipt_sha256):
    """The pack record of each batch, None where its files are missing, changed or from another receipt."""
    records = []
    for b in kd:
        done = ROOT / f"packed-{b.batch_index}.json"
        r = json.loads(done.read_text()) if done.exists() else {}
        kept = r.get("receipt_sha256") == receipt_sha256 and all(
            (OUT / f).is_file() and sha(OUT / f) == digest for f, digest in r["hashes"].items()
        )
        records.append(r if kept else None)
    return records


def published(records, teacher):
    """Whether the directory can stay as it is: every hash in its manifest holds, and it names exactly these files."""
    if None in records or not verify_topk_shard_dir(OUT)[0]:
        return False
    m = json.loads((OUT / "shard_manifest.json").read_text())
    return m.get("teacher_metadata") == teacher and [r["hashes"] for r in records] == [
        {r["file"]: r["sha256"], r["meta_file"]: r["meta_sha256"]} for r in m["batches"]
    ]


def pack(model, kd):
    start = time.monotonic()
    teacher = teacher_metadata(sha(RECEIPT))
    records = packed_records(kd, teacher["receipt_sha256"])
    manifest = OUT / "shard_manifest.json"
    if published(records, teacher):
        return manifest
    # From here no manifest, and no marker of an older export, describes a mix of old and new shards.
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (manifest, OUT / "DONE.json"):
        path.unlink(missing_ok=True)
    sync_dir(OUT)
    for i, b in enumerate(kd):
        if records[i] is not None:
            continue
        idx = b.batch_index
        x = hidden(model, KD_TAG, b)
        z = logits(model, x)
        check(torch.isfinite(z).all().item(), f"Nonfinite KD logits {idx}")
        r = bridge.write_myron_topk_batch_from_hidden_or_logits(
            b,
            OUT,
            precomputed_logits=z,
            logits_already_softcapped=True,
            unpadded_vocab_size=VOCAB,
            logit_softcap=30.0,
            top_k=128,
        )
        del z, x
        r["receipt_sha256"] = teacher["receipt_sha256"]
        r["hashes"] = {f: sha(OUT / f) for f in (r["file"], r["meta_file"])}
        atomic(ROOT / f"packed-{idx}.json", r)
        records[i] = r
        if idx % 16 == 0:
            log("packed", idx + 1, "/", len(kd))
    bridge.finalize_myron_topk_manifest(
        OUT,
        records,
        top_k=128,
        vocab_size=VOCAB,
        logit_softcap=30.0,
        elapsed_seconds=time.monotonic() - start,
        teacher_metadata=teacher,
    )
    stamp_topk_shard_hashes(OUT)
    return manifest


def verify(kd, manifest, outputs):
    outputs.pin(manifest)
    receipt = json.loads(RECEIPT.read_text())
    m = json.loads(manifest.read_text())
    check(
        m["format"] == "myron_topk_shards_v1"
        and m["top_k"] == 128
        and m["vocab_size"] == VOCAB
        and m["logit_softcap"] == 30
        and m["teacher_metadata"]["receipt_sha256"] == sha(RECEIPT)
        and m["teacher_metadata"]["source"] == receipt["kd_teacher"] == KD_TAG,
        "Manifest contract",
    )
    check(
        m["num_examples"] == receipt["inputs"]["kd_rows"] == sum(len(b.labels) for b in kd)
        and m["num_batches"] == len(m["batches"]) == len(kd),
        "Incomplete training data",
    )
    check(
        len(receipt["layers"]) == SPEC.num_layers
        and receipt["expert_count"] == SPEC.total_routed_experts
        and 0 <= receipt["kl_nats"] < math.inf
        and 0 <= receipt["top1_agreement"] <= 1
        and 0 <= receipt["top128_overlap"] <= 1
        and math.isfinite(receipt["assistant_nll_delta_nats"])
        and receipt["experts_per_second"] > 0
        and 4 < receipt["routed_bpw"] < 4.1,
        "Invalid receipt",
    )
    total = 0
    for b, r in zip(kd, m["batches"]):
        idx = b.batch_index
        check(
            r["batch_index"] == idx
            and r["is_replay"] == b.is_replay
            and [r["batch_size"], r["seq_len"]] == list(b.input_ids.shape),
            f"Batch {idx}",
        )
        record = ROOT / f"packed-{idx}.json"
        outputs.pin(record)
        expected = json.loads(record.read_text())
        check(expected["receipt_sha256"] == m["teacher_metadata"]["receipt_sha256"], f"Teacher {idx}")
        for k in ("file", "meta_file"):
            outputs.pin(OUT / r[k])
            check(r[k] == expected[k] and sha(OUT / r[k]) == expected["hashes"][r[k]], f"Digest {idx}")
        with np.load(OUT / r["meta_file"]) as meta:
            for key in ("input_ids", "labels", "is_replay"):
                check(np.array_equal(meta[key], getattr(b, key)), f"Metadata {idx}:{key}")
        sh = load_topk_shard(OUT / r["file"])
        total += (OUT / r["file"]).stat().st_size
        check(
            np.array_equal(sh.tokens, b.input_ids[:, :-1].reshape(-1))
            and np.array_equal(sh.asst_mask, b.labels[:, 1:].reshape(-1) != -100),
            f"Alignment {idx}",
        )
        ids, lp, tail = unpack_topk_logits(sh)
        check(
            ids.shape == (len(sh.tokens), 128)
            and ids.min() >= 0
            and ids.max() < VOCAB
            and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
            and np.isfinite(lp).all()
            and np.allclose(np.exp(lp).sum(1) + tail, 1, atol=2e-5)
            and np.all((0 <= tail) & (tail <= 1)),
            f"Invalid probabilities {idx}",
        )
    check(total == m["total_shard_bytes"], "Byte count")
    loaded = load_offline_topk_batches(OUT)
    check(
        len(loaded) == len(kd) and all(torch.equal(a.labels, b.labels) for a, b in zip(kd, loaded)),
        "Myron offline reader",
    )
    # The completion marker vouches for these files, so they are on disk before it.
    for name in (manifest.name, *(r[k] for r in m["batches"] for k in ("file", "meta_file"))):
        _sync(OUT / name)
    sync_dir(OUT)
    return dict(
        receipt=str(RECEIPT),
        receipt_sha256=sha(RECEIPT),
        manifest=str(manifest),
        shards_sha256=shards_digest(m),
        examples=m["num_examples"],
        batches=len(kd),
        total_shard_bytes=total,
        verified_utc=time.strftime("%FT%TZ", time.gmtime()),
    )


@torch.inference_mode()
def finish(kd, ev, window: VerificationWindow | None = None):
    model = load_tail()
    metrics = evaluate(model, ev)
    log("evaluation", metrics)
    receipt = evidence(metrics, window)
    if (OUT / "MANIFEST.json").exists():
        digest = hashlib.sha256(dumps(receipt).encode()).hexdigest()
        if not published(packed_records(kd, digest), teacher_metadata(digest)):
            raise RuntimeError(MARKED)

    def build():
        atomic(RECEIPT, receipt)
        outputs = FileIdentities()
        outputs.pin(RECEIPT)
        manifest = pack(model, kd)
        verified = verify(kd, manifest, outputs)
        if window is not None:
            window.check_unchanged()
        outputs.check_unchanged()
        return verified

    verified = publish_verified(DONE, build, atomic)
    log("verified", verified)
