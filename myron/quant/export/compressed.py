"""compressed-tensors export through llm-compressor's oneshot."""

from pathlib import Path
import shutil
import time

from . import receipt
from .formats import DEFAULT_IGNORE, recipe


def occupied(out):
    """Whether `out` holds anything but the record of a failed attempt, which the next attempt may replace."""
    names = {p.name for p in Path(out).iterdir()} if Path(out).exists() else set()
    return bool(names - {receipt.NAME}) or (bool(names) and receipt.finished(out) is not None)


def _check_free(out):
    if occupied(out):
        raise ValueError(f"Output directory {out} is not empty")


def export(source, fmt, out, calibration_ids=None, *, ignore=DEFAULT_IGNORE, trust_remote_code=False):
    """Quantize the BF16 checkpoint in `source` to `fmt` and save it compressed in `out`.

    `calibration_ids` is a list of equal-length token-id lists; formats that need no
    calibration (FP8 dynamic) ignore it.
    """
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(out)
    _check_free(out)
    if fmt.calibrated and not calibration_ids:
        raise ValueError(f"{fmt.name} needs calibration text")
    start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(source, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(source, dtype="auto", trust_remote_code=trust_remote_code)
    kwargs = {}
    if fmt.calibrated:
        length = len(calibration_ids[0])
        ds = Dataset.from_dict({"input_ids": calibration_ids,
                                "attention_mask": [[1] * length for _ in calibration_ids]})
        kwargs = dict(dataset=ds, max_seq_length=length, num_calibration_samples=len(calibration_ids),
                      shuffle_calibration_samples=False)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    oneshot(model=model, recipe=recipe(fmt, ignore), **kwargs)
    _check_free(out)  # again: the quantization can take half an hour
    try:
        model.save_pretrained(out, save_compressed=True)
        tok.save_pretrained(out)
    except BaseException:
        # Nothing else was in `out`, so this is part of a checkpoint. It must not pass for a whole one.
        shutil.rmtree(out, ignore_errors=True)
        raise
    peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    # Free the GPU before the gate starts vLLM in another process: on a 22 GB L4 the model
    # left resident here took the memory vLLM needed for the BF16 baseline.
    import gc
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(seconds=round(time.perf_counter() - start, 1),
                peak_gpu_bytes=peak,
                calibration_windows=len(calibration_ids) if fmt.calibrated else 0,
                calibration_length=len(calibration_ids[0]) if fmt.calibrated else 0)
