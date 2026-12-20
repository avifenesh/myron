"""Train and prepare Qwen4, Mistral 5 Flash and Glimmer Tether drafters."""

import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: myron tether {train,flash,glimmer,patch-vllm} [args]\n"
              "  train       online Tether training against an in-process vLLM teacher\n"
              "  flash       Mistral 5 Flash feature harvest and block prediction\n"
              "  glimmer     harvest, fit and score a Glimmer target-state readout\n"
              "  patch-vllm  patch the installed vLLM qwen4_moe model to expose target state")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "glimmer":
        from myron.tether.glimmer import main as glimmer_main
        return glimmer_main(rest)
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
