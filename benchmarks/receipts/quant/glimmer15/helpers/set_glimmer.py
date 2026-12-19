#!/usr/bin/env python3
"""Write the Glimmer entry of the serving base's model_settings.json.  usage: set_glimmer.py key=json ..."""
import json, os, sys
base = os.path.expanduser(os.environ.get("BASE", "~/.omlx-glimmer"))
os.makedirs(base, exist_ok=True)
path = os.path.join(base, "model_settings.json")
data = json.load(open(path)) if os.path.exists(path) else {"models": {}}
entry = data.setdefault("models", {}).setdefault("glimmer15", {})
for kv in sys.argv[1:]:
    key, value = kv.split("=", 1)
    entry[key] = json.loads(value)
json.dump(data, open(path, "w"), indent=2)
print(path, entry)
