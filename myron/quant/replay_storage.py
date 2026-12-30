"""Keep hot residuals separate from retained weights and bind them to a run."""

import json
from pathlib import Path
from uuid import uuid4


def replay_directory(work: Path, drive: Path, override: str | None = None) -> Path:
    """Called under the work lock. A missing volume must never look like a fresh run."""
    binding = work / "replay.json"
    pending = work / "replay.pending"
    legacy = drive / "states"
    requested = Path(override).expanduser().resolve() if override else None
    marker = ".replay-id"
    if binding.exists():
        record = json.loads(binding.read_text())
        root = Path(record["directory"])
        if requested is not None and requested != root:
            raise RuntimeError(f"Resume requires the original replay directory: {root}")
        if not (root / marker).is_file() or (root / marker).read_text() != record["id"]:
            raise RuntimeError(f"Missing or mismatched replay storage: {root}")
        return root

    # Older runs saved KD slots directly on the retained volume.
    existing = any(legacy.glob("kd-exl3-*.safetensors"))
    if existing:
        if not (work / "inputs.json").exists() or (requested and requested != legacy.resolve()):
            raise RuntimeError(f"Existing replay slots require the original run and directory: {legacy}")
        root = legacy.resolve()
    else:
        if (work / "quant-0.json").exists():
            raise RuntimeError("Completed layer without its KD replay slots")
        root = requested or (work / "states").resolve()

    # A start that was stopped before its binding left `pending`, and maybe its marker, whole or cut short.
    record = json.loads(pending.read_text()) if pending.exists() else {}
    found = (root / marker).read_text() if (root / marker).exists() else None
    ours = found is not None and record.get("directory") == str(root) and record["id"].startswith(found)
    foreign = found is not None and not ours
    hint = (f". {root / marker} is from another run, or from a start that was interrupted. Delete that file only if no run "
            "uses the directory") if foreign else ""
    if not existing and root.exists() and any(foreign or p.name != marker for p in root.iterdir()):
        raise RuntimeError(f"New replay directory must be empty: {root}{hint}")
    if foreign:
        raise RuntimeError(f"Existing replay slots are in use: {root}{hint}")
    if not ours:
        record = {"directory": str(root), "id": uuid4().hex}
        tmp = binding.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(pending)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / marker).open("w" if ours else "x") as f:
        f.write(record["id"])
    pending.replace(binding)
    return root
