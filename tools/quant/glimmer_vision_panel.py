#!/usr/bin/env python3
"""Fetch the fixed image panels for Muse Glimmer vision checks from Hugging Face parquet files.

  eval   OUT   the held-out panel: COCO val2017, DocVQA validation and ChartQA test, one question each
  calib  OUT   calibration images from other splits (COCO test2017, DocVQA train, ChartQA val)

Rows are drawn with a fixed seed from one pinned parquet file per source, so a rerun writes the same
images. Each image keeps its original bytes. OUT gets data/images/*, data/panel.jsonl (one row per
image: id, source, split, file, row, question, reference answers, sha256, size) and MANIFEST.json
with the SHA-256 of every file. The eval panel also gets README.md and NEVER-TRAIN.txt: it is for
measurement only and never for training or calibration.

The token at ~/.cache/huggingface/token is read by huggingface_hub; it is never printed.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

# name: repo, pinned revision, parquet file, split, image column, question column, answers column, question override
SOURCES = {
    "eval": [
        ("coco", "lmms-lab/COCO-Caption2017", "3bdd5827e243cc3084ac69a1111e69c3ab9193ff",
         "data/val-00000-of-00002.parquet", "val2017", "image", None, "answer",
         "Describe this image in two sentences: the main subjects, what they are doing, and the setting."),
        ("docvqa", "lmms-lab/DocVQA", "539088ef8a8ada01ac8e2e6d4e372586748a265e",
         "DocVQA/validation-00000-of-00006.parquet", "validation", "image", "question", "answers", None),
        ("chartqa", "HuggingFaceM4/ChartQA", "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
         "data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet", "test", "image", "query", "label", None),
    ],
    "calib": [
        ("coco", "lmms-lab/COCO-Caption2017", "3bdd5827e243cc3084ac69a1111e69c3ab9193ff",
         "data/test-00000-of-00014.parquet", "test2017", "image", None, None, "Describe this image."),
        ("docvqa", "lmms-lab/DocVQA", "539088ef8a8ada01ac8e2e6d4e372586748a265e",
         "DocVQA/train-00002-of-00012.parquet", "train", "image", "question", "answers", None),
        ("chartqa", "HuggingFaceM4/ChartQA", "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
         "data/val-00000-of-00001-0f11003c77497969.parquet", "val", "image", "query", "label", None),
    ],
}
SUFFIX = {b"\xff\xd8": ".jpg", b"\x89P": ".png"}


def sample_rows(count, keys, take, seed):
    """`take` row indices of `count` rows, drawn with `seed`, at most one per key (one image per document)."""
    order = np.random.default_rng(seed).permutation(count)
    picked, seen = [], set()
    for row in order.tolist():
        key = keys[row] if keys is not None else row
        if key in seen:
            continue
        seen.add(key)
        picked.append(row)
        if len(picked) == take:
            return sorted(picked)
    raise ValueError(f"only {len(picked)} distinct rows, {take} wanted")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_of(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(v) for v in value]
    return [str(value)]


def build(kind, out, per_source, seed, cache_dir):
    from huggingface_hub import hf_hub_download
    from PIL import Image

    out = Path(out).expanduser()
    images = out / "data" / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (name, repo, revision, filename, split, image_col, question_col, answer_col, fixed) in \
            enumerate(SOURCES[kind]):
        local = hf_hub_download(repo, filename, repo_type="dataset", revision=revision, cache_dir=cache_dir)
        table = pq.ParquetFile(local)
        columns = [c for c in (question_col, answer_col) if c]
        meta = table.read(columns=columns + (["docId"] if name == "docvqa" else [])).to_pydict() if columns or \
            name == "docvqa" else {}
        count = table.metadata.num_rows
        keys = meta.get("docId")
        picked = sample_rows(count, keys, per_source, seed + index)
        data = table.read(columns=[image_col]).column(image_col)
        for n, row in enumerate(picked):
            cell = data[row].as_py()
            blob = cell["bytes"] if isinstance(cell, dict) else cell
            suffix = SUFFIX.get(blob[:2], ".img")
            ident = f"{name}-{n:03d}"
            path = images / (ident + suffix)
            path.write_bytes(blob)
            with Image.open(io.BytesIO(blob)) as im:
                width, height = im.size
            rows.append({"id": ident, "source": name, "repo": repo, "revision": revision, "file": filename,
                         "split": split, "row": row,
                         "question": fixed or str(meta[question_col][row]),
                         "answers": text_of(meta[answer_col][row]) if answer_col else None,
                         "image": f"images/{path.name}", "sha256": sha256(path), "width": width, "height": height})
    (out / "data" / "panel.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if kind == "eval":
        (out / "NEVER-TRAIN.txt").write_text(
            "Held-out evaluation panel. Never train, tune or calibrate on these images or questions.\n")
        (out / "README.md").write_text(
            "# glimmer-vision-panel\n\n"
            f"Held-out image panel for Muse Glimmer 1.5 vision-tower quantization checks: {len(rows)} images, "
            f"{per_source} each from COCO val2017 (photos, caption prompt), DocVQA validation (documents, one "
            "question each, one image per document) and ChartQA test (charts, one question each).\n\n"
            "- tasks: image description, document VQA, chart QA\n- languages: English\n"
            "- licences: COCO images CC-BY (per image, see COCO terms); DocVQA and ChartQA under their dataset licences "
            "(research use)\n"
            "- provenance: Hugging Face parquet files pinned by revision, rows drawn with a fixed seed "
            "(tools/quant/glimmer_vision_panel.py in Myron)\n"
            "- quality tier: public benchmark rows, unfiltered\n"
            "- held out: yes. never train: yes. never publish as training data.\n")
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    manifest = {"id": "glimmer-vision-panel" if kind == "eval" else "glimmer-vision-calib", "version": "v1",
                "kind": "evals" if kind == "eval" else "calibration", "held_out": kind == "eval",
                "never_train": kind == "eval", "drive_tag": "NEVER-TRAIN" if kind == "eval" else None,
                "seed": seed, "per_source": per_source, "rows": len(rows),
                "files": {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                          for p in files}}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=sorted(SOURCES))
    ap.add_argument("out")
    ap.add_argument("--per-source", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--cache-dir", help="Hugging Face download cache (default: the hub cache)")
    args = ap.parse_args()
    rows = build(args.kind, args.out, args.per_source, args.seed, args.cache_dir)
    print(json.dumps({"rows": len(rows), "by_source": {s: sum(r["source"] == s for r in rows)
                                                      for s in sorted({r["source"] for r in rows})}}))


if __name__ == "__main__":
    main()
