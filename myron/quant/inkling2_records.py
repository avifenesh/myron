"""Validate expert coverage before retirement and again when sealing the receipt."""

from pathlib import Path


def packed_layer(
    directory: Path, layer: int, q: dict, nat: dict, *, experts: int, batches: int,
    tokens: int, teacher: str, plan_sha: str, inputs_sha: str,
) -> list[tuple[Path, dict]]:
    if not (
        q["layer"] == nat["layer"] == layer
        and q["kd_teacher"] == nat["prefix"] == teacher
        and q["kd_batches"] == batches
        and q["kd_tokens"] == tokens
        and q["calibration_sha256"] == nat["calibration_sha256"]
        and nat["inputs"] == inputs_sha
    ):
        raise ValueError(f"Wrong KD provenance {layer}")
    files = []
    first = 0
    for r in q["batches"]:
        if not (
            type(r["first"]) is int
            and type(r["end"]) is int
            and first == r["first"] < r["end"] <= experts
            and r["prefix"] == teacher
            and r["plan"] == plan_sha
            and r["calibration_sha256"] == q["calibration_sha256"]
        ):
            raise ValueError(f"Invalid expert batch {layer}:{first}")
        files.append((directory / f"exl-{layer}-{first}.safetensors", r))
        first = r["end"]
    if first != q["experts"] or first != experts:
        raise ValueError(f"Incomplete layer {layer}")
    return files
