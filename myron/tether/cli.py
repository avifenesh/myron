"""Train and prepare Qwen4 and Mistral 5 Flash Tether drafters."""

import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: myron tether {train,teacher,student,islands,flash,patch-vllm} [args]\n"
              "  train       online Tether training against an in-process vLLM teacher\n"
              "  teacher     prefill-only teacher worker: serves captured features to students\n"
              "  student     train a Tether from teacher features (HTTP feed or spool), no target in process\n"
              "  islands     DiLoCo coordinator / status / init for training across machines\n"
              "  flash       Mistral 5 Flash feature harvest and block prediction\n"
              "  patch-vllm  patch the installed vLLM qwen4_moe model to expose target state")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "train":
        from myron.tether import train as mod
    elif cmd == "teacher":
        from myron.tether import teacher_worker as mod
    elif cmd == "student":
        from myron.tether import student as mod
    elif cmd == "islands":
        from myron.tether import islands as mod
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
