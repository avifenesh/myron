"""The Muse Glimmer vision encoder of a build or of the BF16 release in MLX, and GPTQ calibration on it.

Runs with the serving engine's Python (oMLX's vendored mlx-vlm muse_glimmer), so the tower is the one
oMLX serves. Only the vision tower, adapter, projection and perception norm are built: the language
model is never allocated.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .glimmer import Checkpoint, _quantization

VISION = ("vision_tower.", "vision_adapter.", "vision_projection.", "perception_emb_norm.")
STAGES = (("attn.q_proj", "attn.k_proj", "attn.v_proj"), ("attn.proj",), ("mlp.fc1",), ("mlp.fc2",))


def engine():
    from omlx.patches.mlx_vlm_muse_glimmer_compat import apply_mlx_vlm_muse_glimmer_compat_patch
    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models.muse_glimmer import config, muse_glimmer, processing_muse_glimmer, vision
    return config, muse_glimmer, processing_muse_glimmer, vision


def processor(root, max_image_tokens=1024):
    """The engine's image processor with the build's settings and a cap on merged image tokens."""
    _, _, processing, _ = engine()
    cfg = json.loads((Path(root) / "processor_config.json").read_text())["image_processor"]
    return processing.MuseGlimmerImageProcessor(
        patch_size=cfg["patch_size"], temporal_patch_size=cfg["temporal_patch_size"], merge_size=cfg["merge_size"],
        max_image_tokens=min(max_image_tokens, cfg["max_image_tokens"]), image_mean=cfg["image_mean"],
        image_std=cfg["image_std"], rescale_factor=cfg["rescale_factor"])


class Encoder:
    """Vision encoder of an MLX build (quantized as its config says), a vision-only overlay or the BF16 release."""

    def __init__(self, root, dtype=None):
        import mlx.core as mx
        import mlx.nn as nn
        config_mod, glimmer, _, vision = engine()
        self.root = Path(root)
        raw = json.loads((self.root / "config.json").read_text())
        cfg = config_mod.ModelConfig.from_dict(raw)
        self.cfg = cfg
        self.tower = vision.VisionModel(cfg.vision_config)
        self.adapter = glimmer.VisionAdapter(cfg)
        self.projection = nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False)
        self.norm = glimmer.RMSNormNoScale(cfg.text_config.rms_norm_eps)
        ck = Checkpoint(self.root)
        weights = {}
        for name, row in ck.tensors.items():
            mlx_name = name[len("model."):] if name.startswith("model.") and name[6:].startswith(VISION) else name
            if mlx_name.startswith(VISION):
                weights.setdefault(row[0], []).append((name, mlx_name))
        loaded = {}
        for path, names in weights.items():
            data = mx.load(str(path))
            loaded.update({dst: data[src] for src, dst in names})
        table = _quantization(raw)
        self.quantized = {n[:-len(".scales")] for n in loaded if n.endswith(".scales")}
        holder = nn.Module()
        holder.vision_tower, holder.vision_adapter, holder.vision_projection = self.tower, self.adapter, self.projection

        def predicate(path, module):
            if path not in self.quantized or not hasattr(module, "to_quantized"):
                return False
            entry = table.get(path) if isinstance(table.get(path), dict) else table
            return {"group_size": entry["group_size"], "bits": entry["bits"]}

        if self.quantized:
            nn.quantize(holder, class_predicate=predicate)
        holder.load_weights(list(loaded.items()), strict=True)
        if dtype is not None:  # e.g. float32: the same weights, computed without bfloat16 activations
            holder.set_dtype(getattr(mx, dtype), predicate=lambda d: mx.issubdtype(d, mx.floating))
        mx.eval(holder.parameters())
        self.holder = holder

    def tower_out(self, pixel_values, grid):
        import mlx.core as mx
        dtype = self.tower.patch_embedder.patch_embedding.weight.dtype
        if hasattr(self.tower.patch_embedder.patch_embedding, "scales"):
            dtype = self.tower.patch_embedder.patch_embedding.scales.dtype
        return self.tower(mx.array(pixel_values).astype(dtype), mx.array(grid))

    def encode(self, pixel_values, grid):
        """(tower output after the merge, final embeddings the language model reads)."""
        t = self.tower_out(pixel_values, grid)
        return t, self.norm(self.projection(self.adapter(t)))


def panel(root):
    """Rows of an image panel written by tools/quant/glimmer_vision_panel.py, with absolute image paths."""
    root = Path(root).expanduser()
    rows = [json.loads(line) for line in (root / "data" / "panel.jsonl").read_text().splitlines() if line.strip()]
    for row in rows:
        row["path"] = root / "data" / row["image"]
    return rows


def calibration_images(root, model_root, max_image_tokens):
    """Pixel values and grids of a calibration panel, and how the receipt names it."""
    import hashlib
    proc = processor(model_root, max_image_tokens)
    images = []
    for row in panel(root):
        out = proc([str(row["path"])])
        images.append((out["pixel_values"], out["image_grid_thw"].tolist()))
    manifest = Path(root).expanduser() / "MANIFEST.json"
    return images, {"panel": json.loads(manifest.read_text()).get("id") if manifest.is_file() else None,
                    "panel_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()
                    if manifest.is_file() else None,
                    "max_image_tokens": max_image_tokens}


class _Tap:
    """Wraps a linear layer and sums x^T x of its inputs in float32."""

    def __init__(self, inner, sums, key):
        self.inner, self.sums, self.key = inner, sums, key

    def __call__(self, x):
        import mlx.core as mx
        flat = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        add = flat.T @ flat
        self.sums[self.key] = add if self.key not in self.sums else self.sums[self.key] + add
        mx.eval(self.sums[self.key])
        return self.inner(x)


def _prepare(tower, pixel_values, grid):
    """What VisionModel.__call__ computes before its blocks, per image: windowed hidden states and attention inputs."""
    import mlx.core as mx
    from mlx_vlm.models.muse_glimmer import vision
    grid = [list(map(int, g)) for g in grid]
    full = vision._cu_seqlens(grid)[1:-1]
    window_index, window_cu = vision._window_index(grid, tower.config.pos_emb_height)
    dtype = tower.patch_embedder.patch_embedding.weight.dtype
    h = tower.ln_pre(tower.patch_embedder(mx.array(pixel_values).astype(dtype), grid))
    positions = vision._position_ids(grid)
    if window_index is not None:
        h, positions = h[window_index], positions[window_index]
    cos, sin = tower._rotary(positions)
    mx.eval(h, cos, sin)
    return {"h": h, "cos": cos, "sin": sin, "full": full, "window": window_cu[1:-1]}


def _run_block(block, state, layer_type):
    split = state["full"] if layer_type == "full_attention" else state["window"]
    return block(state["h"], split, state["cos"], state["sin"])


def _install(parent, attr, packed, bits, group):
    """Replace a Linear or QuantizedLinear child with a QuantizedLinear holding the written codes, keeping its bias."""
    import mlx.core as mx
    import mlx.nn as nn
    old = getattr(parent, attr)
    rows = packed["weight"].shape[0]
    cols = packed["weight"].shape[1] * 32 // bits
    new = nn.QuantizedLinear(cols, rows, bias="bias" in old, group_size=group, bits=bits)
    new.weight = mx.array(packed["weight"].view(np.uint32))
    new.scales = mx.array(packed["scales"]).view(mx.bfloat16)
    new.biases = mx.array(packed["biases"]).view(mx.bfloat16)
    if "bias" in old:
        new.bias = old.bias
    setattr(parent, attr, new)
    mx.eval(new.parameters())


STAGE_OF = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "proj": "proj", "fc1": "fc1", "fc2": "fc2"}


def collect_hessians(base, images, out=None, *, log=print):
    """Sum x^T x of the inputs of every linear module of every block of `base`'s tower over `images`, in one pass.

    Writes out/layer{L}.{qkv,proj,fc1,fc2}.npy (float32) and out/index.json, or with out None returns them in
    memory as {(layer, key): array} (about 17.5 GB for the 24 GB build's tower). The inputs come from the base
    tower as it is (no module rewritten yet), so one collection serves every variant; GPTQ on them runs on
    the CPU without the GPU.
    """
    import mlx.core as mx
    held = {}
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
    enc = Encoder(base)
    tower = enc.tower
    types = tower.config.layer_types
    states = [_prepare(tower, pv, g) for pv, g in images]
    started = time.time()
    for li, block in enumerate(tower.layers):
        sums, taps = {}, []
        for part, attr, key in (("attn", "q_proj", "qkv"), ("attn", "proj", "proj"), ("mlp", "fc1", "fc1"),
                                ("mlp", "fc2", "fc2")):
            parent = getattr(block, part)
            taps.append((parent, attr, getattr(parent, attr)))
            setattr(parent, attr, _Tap(getattr(parent, attr), sums, key))
        try:
            for state in states:
                state["h"] = _run_block(block, state, types[li])
                mx.eval(state["h"])
        finally:
            for parent, attr, inner in taps:
                setattr(parent, attr, inner)
        for key, value in sums.items():
            if out is None:
                held[(li, key)] = np.array(value, dtype=np.float32)
            else:
                np.save(out / f"layer{li}.{key}.npy", np.array(value, dtype=np.float32))
        del sums
        mx.clear_cache()
        log(f"layer {li + 1}/{len(tower.layers)} {time.time() - started:.0f}s")
    index = {"layers": len(tower.layers), "images": len(images),
             "patches": sum(int(s["h"].shape[0]) for s in states), "sequential": False}
    if out is None:
        return index, held
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def hessian_of(root, stem):
    from .glimmer_vision import layer_of
    layer, leaf = layer_of(stem)
    return np.load(Path(root) / f"layer{layer}.{STAGE_OF[leaf]}.npy").astype(np.float64)


def calibrate(plan, images, *, damp=0.01, log=print):
    """GPTQ every module of `plan` in tower order on the base build's tower, one stage of a block at a time.

    `images` are (pixel_values, grid) pairs. Each stage's inputs are taken with every earlier module already
    rewritten, so a module's error is fitted to what the rewritten tower feeds it. Returns the results by stem
    for Plan.write.
    """
    import mlx.core as mx
    enc = Encoder(plan.base)
    tower = enc.tower
    types = tower.config.layer_types
    states = [_prepare(tower, pv, g) for pv, g in images]
    tokens = sum(int(s["h"].shape[0]) for s in states)
    results, started = {}, time.time()
    chosen = set(plan.stems)
    for li, block in enumerate(tower.layers):
        for stage in STAGES:
            stems = [f"vision_tower.layers.{li}.{p}" for p in stage if f"vision_tower.layers.{li}.{p}" in chosen]
            if not stems:
                continue
            sums = {}
            parents = []
            for stem in stems:
                part, attr = stem.split(".")[-2:]
                parent = getattr(block, part)
                parents.append((stem, parent, attr, getattr(parent, attr)))
                setattr(parent, attr, _Tap(getattr(parent, attr), sums, stage[0]))
            try:
                for state in states:
                    mx.eval(_run_block(block, state, types[li]))
            finally:
                for stem, parent, attr, inner in parents:
                    setattr(parent, attr, inner)
            hessian = np.array(sums[stage[0]], dtype=np.float64)
            for stem, parent, attr, _ in parents:
                results[stem] = plan.quantize(stem, hessian, "gptq", damp=damp)
                _install(parent, attr, results[stem], plan.bits, plan.group)
            del sums, hessian
        for state in states:
            state["h"] = _run_block(block, state, types[li])
            mx.eval(state["h"])
        mx.clear_cache()
        log(f"layer {li + 1}/{len(tower.layers)} {time.time() - started:.0f}s")
    return results, {"images": len(images), "patches": tokens, "damp": damp}
