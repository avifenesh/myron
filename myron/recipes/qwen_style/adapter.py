"""Save the PEFT adapter, label mapping and classifier together."""

import json
from pathlib import Path

from safetensors.torch import load_file, save_file

from myron.quant.affine.qwen import SOURCES, sha256
from .model import Classifier


def save(model, path, *, name, profile, label_names):
    path = Path(path)
    if (len(label_names) != model.head.out_features or len(set(label_names)) != len(label_names)
            or not all(isinstance(s, str) and s for s in label_names)):
        raise ValueError("Expected a distinct string for every class")
    path.mkdir(parents=True, exist_ok=False)
    model.backbone.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    save_file(model.head.state_dict(), str(path / "classifier.safetensors"))
    cfg = model.backbone.peft_config["default"]
    meta = dict(model=name, revision=SOURCES[name].revision, profile=profile,
                label_names=list(label_names), rank=cfg.r, last_layers=len(cfg.layers_to_transform),
                manifest_sha256=model.manifest_sha256,
                format="drinkme-style-v1", pooling="masked_mean",
                **({} if model.pool_layers is None else {"pool_layers": list(model.pool_layers)}),
                files={f: sha256(path / f) for f in (
                    "classifier.safetensors", "adapter_config.json", "adapter_model.safetensors",
                )})
    (path / "style.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def metadata(path, name, profile):
    path = Path(path)
    meta = json.loads((path / "style.json").read_bytes())
    if (meta["format"] != "drinkme-style-v1" or meta["model"] != name or meta["profile"] != profile
            or meta["revision"] != SOURCES[name].revision or meta["pooling"] != "masked_mean"):
        raise ValueError("Different classifier, quantization profile or source revision")
    labels = meta["label_names"]
    if (not isinstance(labels, list) or len(labels) < 2 or not all(isinstance(s, str) and s for s in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Invalid label mapping")
    for f in ("classifier.safetensors", "adapter_config.json", "adapter_model.safetensors"):
        if sha256(path / f) != meta["files"][f]:
            raise ValueError(f"Corrupt file: {f}")
    return meta


def restore(model, path, *, name, profile):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    path = Path(path)
    meta = metadata(path, name, profile)
    if meta.get("manifest_sha256") != model.manifest_sha256:
        raise ValueError("Different frozen checkpoint; use the original base pack")
    cfg = model.backbone.peft_config["default"]
    pool = meta.get("pool_layers")
    if (len(meta["label_names"]) != model.head.out_features or meta["rank"] != cfg.r
            or meta["last_layers"] != len(cfg.layers_to_transform)
            or (None if pool is None else tuple(pool)) != model.pool_layers):
        raise ValueError("Different classifier width, LoRA rank, depth or pooled layers")
    state = load_file(path / "adapter_model.safetensors")
    expected = get_peft_model_state_dict(model.backbone, save_embedding_layers=False)
    if (state.keys() != expected.keys() or any(state[k].shape != v.shape or state[k].dtype != v.dtype
                                               for k, v in expected.items())):
        raise ValueError("LoRA weights do not match the selected adapter")
    result = set_peft_model_state_dict(model.backbone, state)
    if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
        raise ValueError("Incomplete LoRA restore")
    model.head.load_state_dict(load_file(path / "classifier.safetensors"), strict=True)
    return meta["label_names"]


def load(base, path, *, name, profile):
    """Wrap a fresh frozen backbone and return the fine-tuned model and ordered labels."""
    meta = metadata(path, name, profile)
    model = Classifier(base, rank=meta["rank"], labels=len(meta["label_names"]), last_layers=meta["last_layers"],
                       pool_layers=meta.get("pool_layers"))
    return model.eval(), restore(model, path, name=name, profile=profile)
