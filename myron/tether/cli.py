"""Train and prepare Qwen4 and Mistral 5 Flash Tether drafters."""

import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: myron tether {train,flash,patch-vllm} [args]\n"
              "  train       online Tether training against an in-process vLLM teacher\n"
              "  flash       Mistral 5 Flash feature harvest and block prediction\n"
              "  patch-vllm  register qwen4_moe in an installed vLLM 0.35.0 (0.36.0 and later have it)")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "train":
        from myron.tether import train as mod
    elif cmd == "flash":
        from myron.tether import flash_train as mod
    elif cmd == "patch-vllm":
        from myron.tether import vllm_patch as mod
    else:
        print(f"myron tether: unknown command {cmd!r}", file=sys.stderr)
        return 2
    sys.argv = [f"myron tether {cmd}"] + rest
    mod.main()
    return 0
