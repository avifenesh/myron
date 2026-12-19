import json, sys
c = json.load(open(sys.argv[1]))
t = c.get("text_config", c)
keys = [k for k in t if any(s in k for s in ("head", "layer", "window", "hidden_size", "global", "attn", "model_type"))]
for k in keys:
    v = t[k]
    s = json.dumps(v)
    print(k, s if len(s) < 300 else s[:300] + "...")
print("model_type", c.get("model_type"))
