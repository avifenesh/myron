"""Validate run identity and expert coverage before retirement and publication."""

from collections.abc import Callable
import json
from pathlib import Path

from .artifacts import sha


def _source(raw: Path) -> dict:
    return dict(
        source_config_sha256=sha(raw / "config.json"),
        source_index_sha256=sha(raw / "model.safetensors.index.json"),
    )


def check_source(plan: dict, raw: Path) -> None:
    if any(plan.get(key) != digest for key, digest in _source(raw).items()):
        raise ValueError("Missing or changed source metadata: use a fresh work directory")


def bind_plan(path: Path, recipe: dict, raw: Path, write: Callable[[Path, dict], None]) -> None:
    """Every batch pins the serialized plan. Never rewrite it on resume."""
    if path.exists():
        original = json.loads(path.read_bytes())
        check_source(original, raw)
        if original != json.loads(json.dumps(dict(recipe, **_source(raw)), allow_nan=False)):
            raise ValueError("Plan changed")
    else:
        write(path, dict(recipe, **_source(raw)))


def publish_verified(marker: Path, build: Callable[[], dict], write: Callable[[Path, dict], None]) -> dict:
    """During a retry no previous completion marker may describe the new files."""
    marker.unlink(missing_ok=True)
    verified = build()
    write(marker, verified)
    return verified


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
