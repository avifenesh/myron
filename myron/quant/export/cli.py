"""myron quant export MODEL --format F[,F...] --out DIR"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

from . import calib, compressed, formats, gate, gguf, receipt, verdict

# Weights in formats the export does not read. All other files of a repository are downloaded: a list of wanted
# files silently loses the ones it does not know, as it lost chat_template.jinja.
UNREAD_WEIGHTS = ["*.bin", "*.pt", "*.pth", "*.ckpt", "*.h5", "*.msgpack", "*.ot", "*.onnx", "*.onnx_data*",
                  "*.gguf", "*.tflite", "*.nemo", "*.npz", "*.mlmodel"]
CALIB_SAMPLES, CALIB_LENGTH = 256, 2048  # for compressed-tensors; the GGUF importance matrix has its own defaults


def build_parser():
    p = argparse.ArgumentParser(
        prog="myron quant export", description=__doc__.strip(),
        epilog="Exit status: 0 when every format was exported, 1 when one of them failed, 2 when the request was "
               "refused. A FAIL verdict does not change it; the verdict is in the receipt.")
    p.add_argument("model", help="Hugging Face model id or local directory with a BF16/FP16 checkpoint")
    p.add_argument("--revision", help="Hub revision to pin (default: the current main, recorded in the receipt)")
    p.add_argument("--format", required=True,
                   help=f"Comma-separated formats: {', '.join(formats.FORMATS)}")
    p.add_argument("--out", type=Path, required=True, help="Output root; one subdirectory per format")
    p.add_argument("--calibration", type=Path, help="JSONL (field 'text') or text file; default: pinned UltraChat")
    p.add_argument("--heldout", type=Path, help="JSONL or text file for the gate; default: pinned WikiText-2 test")
    p.add_argument("--calib-samples", type=int, help=f"Calibration windows (default: {CALIB_SAMPLES}, and "
                                                     f"{gguf.IMATRIX_CHUNKS} for a GGUF importance matrix)")
    p.add_argument("--calib-length", type=int, help=f"Tokens per calibration window (default: {CALIB_LENGTH}, and "
                                                    f"{gguf.IMATRIX_CTX} for a GGUF importance matrix)")
    p.add_argument("--gate-windows", type=int, default=64)
    p.add_argument("--gate-length", type=int, default=512)
    p.add_argument("--no-gate", action="store_true", help="Skip the quality gate (not recommended)")
    p.add_argument("--vllm-python", type=Path, help="Python of a vLLM environment for compressed-tensors gates")
    p.add_argument("--llama-cpp", type=Path, help="llama.cpp checkout (default: build the pinned tag in ~/.cache)")
    p.add_argument("--ignore", action="append", default=[], help="Extra module patterns to leave unquantized")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--keep-work", action="store_true",
                   help="Keep this run's BF16 GGUF, importance matrix and gate scores in OUT/.work (no later run "
                        "reads them)")
    p.add_argument("--skip-disk-check", action="store_true")
    p.add_argument("--no-repair", action="store_true",
                   help="Do not retry a failing GGUF with sensitive tensors kept in BF16")
    return p


def _source(model, revision):
    path = Path(model).expanduser()
    if path.is_dir():
        return path, None, str(path)
    from huggingface_hub import HfApi, snapshot_download
    sha = HfApi().model_info(model, revision=revision).sha
    return Path(snapshot_download(model, revision=sha, ignore_patterns=UNREAD_WEIGHTS)), sha, model


def _texts(args):
    """Calibration and held-out text, and what the receipt says about where they come from."""
    if args.calibration:
        cal_texts = calib.read_texts(args.calibration)
        cal = dict(path=str(args.calibration), sha256=receipt.sha256(args.calibration))
    else:
        n, c, s = calib.DEFAULT_CALIBRATION
        cal_texts, cal_sha = calib.hub_texts(n, c, s, limit=(args.calib_samples or CALIB_SAMPLES) * 4)
        cal = dict(dataset=n, split=s, revision=cal_sha)
    if args.heldout:
        held_texts = calib.read_texts(args.heldout)
        held = dict(path=str(args.heldout), sha256=receipt.sha256(args.heldout))
    else:
        n, c, s = calib.DEFAULT_HELDOUT
        held_texts, held_sha = calib.hub_texts(n, c, s, limit=100000)
        held = dict(dataset=n, config=c, split=s, revision=held_sha)
    return cal_texts, held_texts, dict(calibration=cal, heldout=held)


def _request(args, fmt, source, data, gpu):
    """The part of a receipt that is known before the export: what it is made from, and how."""
    skipped = "--no-gate" if args.no_gate else formats.vllm_gate_blocked(fmt, gpu.get("capability"))
    read = dict(calibration=fmt.calibrated, heldout=not skipped)
    request = dict(receipt_version=receipt.VERSION, **source, format=fmt.name, scheme=fmt.scheme,
                   algorithm=fmt.algorithm, data={k: v for k, v in data.items() if read[k]})
    if fmt.kind == "compressed":
        request.update(ignore=[*formats.DEFAULT_IGNORE, *args.ignore], trust_remote_code=args.trust_remote_code)
        if fmt.calibrated:
            request.update(calib_samples=args.calib_samples or CALIB_SAMPLES,
                           calib_length=args.calib_length or CALIB_LENGTH)
    if skipped:
        request["gate"] = dict(skipped=skipped)
    else:
        request.update(gate_windows=args.gate_windows, gate_length=args.gate_length)
    return request


def _difference(out, request):
    """Why the content of `out` is not a finished export of this same request, or None when it is."""
    done = receipt.read(out)
    if done is None:
        return "it has no receipt"
    if "failed" in done:
        return f"its last attempt failed: {done['failed'].splitlines()[0][:200]}"
    if done.get("receipt_version") != receipt.VERSION:
        return "its receipt is from an earlier version of Myron, which could record another export's gate numbers"
    if other := [k for k, v in request.items() if done.get(k) != v]:
        return f"its receipt differs in {', '.join(other)}"
    if receipt.files(out, done["files"]) != done["files"]:
        return "its files are not the ones its receipt lists"
    return None


def _check_disk(out, fmts, src):
    source_bytes = sum(p.stat().st_size for p in Path(src).glob("*.safetensors"))
    out.mkdir(parents=True, exist_ok=True)
    need, free = formats.disk_needed(fmts, source_bytes), shutil.disk_usage(out).free
    if need > free:
        old = out / ".work"
        clear = f"delete what earlier runs left in {old}, " if old.is_dir() and any(old.iterdir()) else ""
        raise ValueError(f"These formats need about {need / 2**30:.0f} GiB in {out} and "
                         f"{free / 2**30:.0f} GiB is free; {clear}export fewer formats or pass --skip-disk-check")


def run(args):
    fmts = [formats.get(name) for name in dict.fromkeys(n.strip() for n in args.format.split(",")) if name]
    if not fmts:
        raise ValueError("Choose at least one format")
    sizes = (args.calib_samples, args.calib_length, args.gate_windows, args.gate_length)
    if any(size is not None and size < 1 for size in sizes):
        raise ValueError("Sizes must be positive")
    if not args.no_gate and any(f.engine == "vllm" for f in fmts) and not args.vllm_python:
        raise ValueError("compressed-tensors gates need --vllm-python (a vLLM environment), or pass --no-gate")
    if args.calibration:
        calib.check_calibration(args.calibration)
    src, sha, name = _source(args.model, args.revision)
    cal_texts, held_texts, data = _texts(args)
    source, gpu = dict(source=name, source_revision=sha), receipt.gpu()
    if sha is None:
        source["source_files"] = receipt.fingerprint(src, skip=[args.out / n for n in (".work", *formats.FORMATS)])

    results, todo, taken = {}, [], []
    for fmt in fmts:
        out, request = args.out / fmt.name, _request(args, fmt, source, data, gpu)
        if fmt.kind != "compressed" or not compressed.occupied(out):
            todo.append((fmt, request))
        elif why := _difference(out, request):
            taken.append(f"{out} is not empty, and {why}")
        else:
            results[fmt.name] = _summary(receipt.read(out))
            judged = results[fmt.name]["verdict"]["verdict"]
            print(f"{fmt.name}: already exported, verdict {judged} -> {out / receipt.NAME}", flush=True)
    if taken:
        raise ValueError(f"{'; '.join(taken)}. Nothing was exported. Leave the format out to keep what is there, "
                         "delete it to export it again, or choose another --out")
    if not todo:
        return results

    if not args.skip_disk_check:
        _check_disk(args.out, [fmt for fmt, _ in todo], src)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=args.trust_remote_code)
    calib.check_disjoint(cal_texts, held_texts)
    cal_ids = held_ids = None
    if any(fmt.calibrated and fmt.kind == "compressed" for fmt, _ in todo):
        cal_ids = calib.windows(tok, cal_texts, args.calib_length or CALIB_LENGTH, args.calib_samples or CALIB_SAMPLES)
    if not args.no_gate:
        held_ids = calib.windows(tok, held_texts, args.gate_length, args.gate_windows)
    (args.out / ".work").mkdir(parents=True, exist_ok=True)
    # Every run has its own directory: what another one left can come from another model, text or setting.
    work = Path(tempfile.mkdtemp(prefix="run-", dir=args.out / ".work"))
    shared = {}  # made once for all formats of this run: the llama.cpp build, the BF16 scores and files
    failed = []
    try:
        for fmt, request in todo:
            rec = dict(tool="myron quant export", **request, engine=fmt.engine, note=fmt.note, gpu=gpu)
            try:
                results[fmt.name] = _one(args, fmt, rec, src, cal_texts, held_texts, cal_ids, held_ids, work, shared)
            except Exception as exc:  # record the failure and go on to the next format
                failed.append(fmt.name)
                out = args.out / fmt.name
                out.mkdir(parents=True, exist_ok=True)
                _write_receipt(out, fmt, dict(tool="myron quant export", **request,
                                              failed=f"{type(exc).__name__}: {exc}"[:4000]))
                print(f"{fmt.name}: FAILED {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    finally:
        if args.keep_work:
            print(f"Work files kept in {work}", flush=True)
        else:
            shutil.rmtree(work)
    if failed:
        raise RuntimeError(f"Failed formats: {', '.join(failed)}")
    return results


def _summary(rec):
    return {k: rec.get(k) for k in ("verdict", "gate", "wall_seconds")}


def _gguf_name(source, fmt):
    return f"{Path(source).name}-{fmt.scheme}.gguf"


def _write_receipt(out, fmt, rec, made=None):
    """Write `rec` as the receipt of `out`, and put the finished GGUF `made` in its place there. A GGUF folder can
    hold several models: myron-export.json is the last one's, and the receipt it replaces moves beside the file it
    describes."""
    if fmt.kind != "gguf":
        return receipt.write(out, rec)
    file, last, moves = _gguf_name(rec["source"], fmt), receipt.read(out), []
    if made:
        rec = dict(rec, files=receipt.files(made.parent, [file]))
        moves.append((made, out / file))
    other = last and _gguf_name(last["source"], fmt)
    if last and other != file and not ("failed" in rec and receipt.finished(out, file)):
        moves.append((out / receipt.NAME, out / f"{other}.{receipt.NAME}"))
    path = receipt.write(out, rec, file, moves)
    if path.name == receipt.NAME:
        (out / f"{file}.{receipt.NAME}").unlink(missing_ok=True)
    return path


def _one(args, fmt, rec, src, cal_texts, held_texts, cal_ids, held_ids, work, shared):
    out = args.out / fmt.name
    start = time.perf_counter()
    skipped, made = "gate" in rec, None
    if fmt.kind == "compressed":
        rec["export"] = compressed.export(src, fmt, out, cal_ids, ignore=rec["ignore"],
                                          trust_remote_code=args.trust_remote_code)
        rec["versions"] = receipt.versions("llmcompressor", "compressed-tensors", "transformers", "torch")
        if not skipped:
            if "bf16_scores" not in shared:
                base = gate.vllm_scores(args.vllm_python, src, held_ids, work / "base-vllm.npz")
                # Noise floor: the same BF16 model with one sequence per batch instead of many.
                again = gate.vllm_scores(args.vllm_python, src, held_ids, work / "base-vllm-seq1.npz", max_num_seqs=1)
                shared["bf16_scores"] = base, gate.compare(base, again)
            base, noise = shared["bf16_scores"]
            quant = gate.vllm_scores(args.vllm_python, out, held_ids, work / f"{fmt.name}-vllm.npz")
            rec["versions"]["vllm"] = quant["vllm"]
            rec["gate"] = gate.compare(base, quant)
            rec["gate"]["noise_floor"] = {k: noise[k] for k in (
                "top1_agreement_pct", "topk_overlap_pct", "mean_abs_delta_logprob", "p999_abs_delta_logprob",
                "max_abs_delta_logprob", "ppl_quant")}
            rec["verdict"] = verdict.judge(fmt, rec["gate"], noise)
    else:
        if "llama" not in shared:
            shared["llama"] = gguf.ensure_llama_cpp(args.llama_cpp)
        root, bin_dir, commit = shared["llama"]
        if "base" not in shared:
            rec["convert_seconds"] = gguf.convert(root, src, work / "base-bf16.gguf")
            shared["base"] = work / "base-bf16.gguf"
        base = shared["base"]
        out.mkdir(parents=True, exist_ok=True)
        target = out / _gguf_name(rec["source"], fmt)
        made = work / target.name
        imat, size = None, False
        if fmt.calibrated:
            if "imatrix" not in shared:
                cal_txt = work / "calibration.txt"
                cal_txt.write_text("\n\n".join(cal_texts), encoding="utf-8")
                # `used` corrects the number of chunks when the text is shorter than that.
                size = dict(ctx=args.calib_length or gguf.IMATRIX_CTX, chunks=args.calib_samples or gguf.IMATRIX_CHUNKS)
                rec["imatrix_seconds"] = gguf.imatrix(bin_dir, base, cal_txt, work / "imatrix.gguf", **size, used=size)
                shared["imatrix"] = work / "imatrix.gguf", size
            imat, size = shared["imatrix"]
        rec["export"] = dict(seconds=gguf.quantize(bin_dir, base, made, fmt.scheme, imat), imatrix=size)
        # Beside finished exports the file waits in the work directory until it is finished too. Without any it goes
        # to its place now, so that a gate that crashes leaves it beside its failure record.
        if receipt.finished(out, target.name) is None:
            made = Path(shutil.move(made, target))
        label = gguf.LLAMA_CPP_TAG if commit == gguf.LLAMA_CPP_COMMIT else "unpinned"
        rec["versions"] = dict(llama_cpp=label, llama_cpp_commit=commit,
                               **receipt.versions("gguf", "transformers", "torch"))
        if not skipped:
            held_txt = work / "heldout.txt"
            held_txt.write_text("\n\n".join(held_texts), encoding="utf-8")
            rec["gate"] = gguf.gate(bin_dir, base, made, held_txt, work, ctx=args.gate_length,
                                    chunks=args.gate_windows, reuse_base="base_logits" in shared)
            shared["base_logits"] = True
            rec["verdict"] = verdict.judge(fmt, rec["gate"])
            if rec["verdict"]["verdict"] == "FAIL" and not args.no_repair:
                rec["repair"] = _repair_gguf(gguf, bin_dir, base, made, fmt, imat, held_txt, work, args, rec)
    if skipped:
        rec["verdict"] = verdict.judge(fmt, rec["gate"])
    rec["wall_seconds"] = round(time.perf_counter() - start, 1)
    path = _write_receipt(out, fmt, rec, made)
    result = _summary(rec)
    print(f"{fmt.name}: {json.dumps(result, default=str)[:400]} -> {path}", flush=True)
    return result


def _repair_gguf(gguf, bin_dir, base, target, fmt, imat, held_txt, work, args, rec):
    """Keep more tensors in BF16, step by step, until the export passes or the ladder ends.
    Each attempt is recorded; the file at `target` is replaced only by a passing attempt."""
    attempts = []
    for step in formats.GGUF_REPAIR:
        trial = work / f"{target.stem}.trial.gguf"
        gguf.quantize(bin_dir, base, trial, fmt.scheme, imat, extra=step["args"])
        result = gguf.gate(bin_dir, base, trial, held_txt, work, ctx=args.gate_length, chunks=args.gate_windows,
                           reuse_base=True)
        judged = verdict.judge(fmt, result)
        attempts.append(dict(step=step["name"], args=list(step["args"]), gate=result, verdict=judged))
        if judged["verdict"] != "FAIL":
            shutil.move(trial, target)
            rec["gate"], rec["verdict"] = result, judged
            rec["export"]["kept_bf16"] = step["name"]
            break
        trial.unlink(missing_ok=True)
    return attempts


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (ValueError, PermissionError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
