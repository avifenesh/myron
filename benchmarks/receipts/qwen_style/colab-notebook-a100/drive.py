
# Run the Colab notebook's cells in order on a plain Linux GPU box.
# google.colab is stubbed: upload is a no-op (the files are already in place), download records the path.
import json
import sys
import types
import pathlib
import time
nb = json.load(open(sys.argv[1]))
work = pathlib.Path(sys.argv[2])
colab = types.ModuleType("google.colab"); files = types.SimpleNamespace(
    upload=lambda target_dir=None: print("[stub] upload skipped"),
    download=lambda p: print("[stub] download", p))
colab.files = files
google = types.ModuleType("google"); google.colab = colab
sys.modules["google"] = google; sys.modules["google.colab"] = colab
ns = {}
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"]).replace("Path('/content')", f"Path({str(work)!r})")
    t = time.time()
    print(f"=== cell {i} start", flush=True)
    exec(compile(src, f"cell{i}", "exec"), ns)
    print(f"=== cell {i} done in {time.time()-t:.1f}s", flush=True)
print("NOTEBOOK_DONE")
