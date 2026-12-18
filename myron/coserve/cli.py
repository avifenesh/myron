"""myron coserve: serve a quantized model with vLLM and train QLoRA on the same base, on one GPU."""

import argparse
import json
from pathlib import Path

DEFAULT_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


def load_adapter(model, adapter_dir):
    """Copy a PEFT adapter written by save_peft_pretrained back into the model's LoRALinear modules."""
    import torch
    from safetensors.torch import load_file

    from myron.adapters.lora import LoRALinear
    tensors = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            pre = f"base_model.model.{name}"
            with torch.no_grad():
                mod.lora_a.copy_(tensors[pre + ".lora_A.weight"])
                mod.lora_b.copy_(tensors[pre + ".lora_B.weight"])
            n += 1
    if n == 0 or 2 * n != len(tensors):
        raise ValueError(f"Adapter has {len(tensors)} tensors for {n} LoRA modules")
    return n


def main(argv=None):
    p = argparse.ArgumentParser(prog="myron coserve", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="Check that the imported training base decodes to the served weights exactly")
    v.add_argument("base")
    v.add_argument("--limit", type=int, default=None)

    i = sub.add_parser("init-adapter", help="Write a zero-effect adapter with the trainer's layout")
    i.add_argument("base")
    i.add_argument("out")
    i.add_argument("--rank", type=int, default=16)
    i.add_argument("--alpha", type=float, default=32.0)
    i.add_argument("--targets", default=DEFAULT_TARGETS)
    i.add_argument("--served-name", default="base")

    t = sub.add_parser("train", help="QLoRA on the served base (one process, yields to the server)")
    t.add_argument("--base", required=True)
    t.add_argument("--train", required=True, help="JSONL with a text field")
    t.add_argument("--heldout", required=True, help="JSONL with a text field, disjoint from --train")
    t.add_argument("--out", required=True)
    t.add_argument("--governor", choices=("greedy", "polite", "idle"), default="polite")
    t.add_argument("--metrics-url", default="http://127.0.0.1:8000/metrics")
    t.add_argument("--endpoint", default=None, help="vLLM base URL to push accepted adapters to")
    t.add_argument("--adapter-name", default="live")
    t.add_argument("--served-name", default="base")
    t.add_argument("--push-every", type=int, default=0, help="Gate and push every N optimizer steps (0: never)")
    t.add_argument("--gate-tolerance", type=float, default=0.0, help="Accept if held-out loss <= best * (1 + tol)")
    t.add_argument("--heldout-windows", type=int, default=16)
    t.add_argument("--train-windows", type=int, default=2048)
    t.add_argument("--seq", type=int, default=1024)
    t.add_argument("--batch", type=int, default=1)
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=float, default=32.0)
    t.add_argument("--targets", default=DEFAULT_TARGETS)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--duration", type=float, default=0.0)
    t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--stop-file", default=None)
    t.add_argument("--ready-file", default=None)
    t.add_argument("--seed", type=int, default=0)

    q = sub.add_parser("parity", help="Per-token log-probs: trainer vs server, adapter on and off")
    q.add_argument("base")
    q.add_argument("adapter")
    q.add_argument("--heldout", required=True)
    q.add_argument("--endpoint", default="http://127.0.0.1:8000")
    q.add_argument("--windows", type=int, default=8)
    q.add_argument("--seq", type=int, default=512)
    q.add_argument("--rank", type=int, default=16)
    q.add_argument("--alpha", type=float, default=32.0)
    q.add_argument("--targets", default=DEFAULT_TARGETS)

    b = sub.add_parser("bench", help="Serving latency and training rate with the trainer off, greedy, polite, idle")
    b.add_argument("--base", required=True, help="compressed-tensors W4A16/W8A16 checkpoint directory")
    b.add_argument("--vllm-python", required=True)
    b.add_argument("--train", required=True)
    b.add_argument("--heldout", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--port", type=int, default=8000)
    b.add_argument("--gpu-mem", type=float, default=0.55)
    b.add_argument("--shapes", default="chat-c1,chat-c4,long-c2")
    b.add_argument("--modes", default="none,greedy,polite,idle")
    b.add_argument("--train-only-s", type=float, default=120.0)
    b.add_argument("--swap-every", type=int, default=10, help="Push every N steps in the swap phase (0: skip)")
    b.add_argument("--swap-shape", default="swap-c4")
    b.add_argument("--no-lora-reference", action="store_true", help="Also serve without LoRA for its overhead")
    b.add_argument("--seq", type=int, default=1024)
    b.add_argument("--batch", type=int, default=1)
    b.add_argument("--accum", type=int, default=4)
    b.add_argument("--rank", type=int, default=16)
    b.add_argument("--lr", type=float, default=1e-4)

    args = p.parse_args(argv)
    if args.cmd == "verify":
        from .base import verify
        print(json.dumps(verify(args.base, limit=args.limit)))
    elif args.cmd == "init-adapter":
        from .train import init_adapter
        path = init_adapter(args.base, args.out, args.targets.split(","), args.rank, args.alpha, args.served_name)
        print(json.dumps(dict(path=str(path))))
    elif args.cmd == "train":
        from .train import train
        print(json.dumps({k: v for k, v in train(args).items() if k != "pushes"}))
    elif args.cmd == "parity":
        from transformers import AutoTokenizer

        from .base import inject, load_base
        from .parity import parity
        from .train import read_jsonl_texts, token_windows
        model, _ = load_base(args.base)
        inject(model, args.targets.split(","), args.rank, args.alpha)
        load_adapter(model, args.adapter)
        model.eval()
        tok = AutoTokenizer.from_pretrained(args.base)
        windows = token_windows(tok, read_jsonl_texts(args.heldout), args.seq, limit=args.windows)
        print(json.dumps(parity(model, windows, args.endpoint, "base", "live")))
    elif args.cmd == "bench":
        from .bench import run
        rec = run(args)
        print(json.dumps(dict(out=args.out, phases=list(rec["phases"]))))
    return 0
