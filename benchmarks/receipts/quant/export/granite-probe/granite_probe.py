import json
import sys
from pathlib import Path
from myron.quant.export import gguf
root, bin_dir, commit = gguf.ensure_llama_cpp()
src = Path(sys.argv[1])
work = Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)
base = work / "base-bf16.gguf"
if not base.exists():
    gguf.convert(root, src, base)
held = Path("out/granite-3.3-8b-instruct/.work/heldout.txt")
res = {}
for name, extra in [("q8_0", []), ("q8_0-embd-bf16", ["--token-embedding-type", "bf16"]),
                    ("q8_0-embd-out-bf16", ["--token-embedding-type", "bf16", "--output-tensor-type", "bf16"])]:
    out = work / f"{name}.gguf"
    if not out.exists():
        gguf._run([bin_dir / "llama-quantize", *extra, base, out, "Q8_0"])
    r = gguf.gate(bin_dir, base, out, held, work)
    res[name] = {k: r[k] for k in ("kl_mean", "kl_p99", "kl_max", "top1_agreement_pct", "ppl_quant", "ppl_base")}
    print(name, json.dumps(res[name]), flush=True)
READ_SCALES = ("import gguf,sys; r=gguf.GGUFReader(sys.argv[1]); "
               "print({k: r.fields[k].parts[-1].tolist() for k in r.fields if 'scale' in k or 'multiplier' in k})")
info = gguf._run([sys.executable, "-c", READ_SCALES, str(base)])
print("scales", info.strip()[-600:])
json.dump(res, open(work / "probe.json", "w"), indent=2)
