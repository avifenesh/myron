"""Write a serving base for the dispatch trace: the Glimmer entry of the full-context run, with the 8-bit KV format on or off.

usage: set_base.py BASE affine8|native DRAFTER_DIR
Copies settings.json and the glimmer15 entry of model_settings.json from ~/.omlx-glimmer into BASE.
"""
import json
import os
import sys

base, mode, drafter = sys.argv[1:4]
os.makedirs(base, exist_ok=True)
source = os.path.expanduser("~/.omlx-glimmer")
with open(os.path.join(source, "settings.json"), encoding="utf-8") as fh:
    settings = json.load(fh)
serve_dir = os.path.join(os.path.dirname(base), "serve")
settings["model"]["model_dirs"], settings["model"]["model_dir"] = [serve_dir], serve_dir
with open(os.path.join(base, "settings.json"), "w", encoding="utf-8") as fh:
    json.dump(settings, fh, indent=2)
with open(os.path.join(source, "model_settings.json"), encoding="utf-8") as fh:
    model_settings = json.load(fh)
entry = model_settings["models"]["glimmer15"]
entry.update(dflash_enabled=True, dflash_draft_model=drafter, dflash_draft_quant_enabled=False,
             turboquant_kv_enabled=mode == "affine8", turboquant_kv_scheme="affine8", turboquant_kv_bits=8)
model_settings["models"] = {"glimmer15": entry}
with open(os.path.join(base, "model_settings.json"), "w", encoding="utf-8") as fh:
    json.dump(model_settings, fh, indent=2)
print(mode, {key: entry[key] for key in ("turboquant_kv_enabled", "turboquant_kv_scheme", "turboquant_kv_bits", "dflash_enabled")})
