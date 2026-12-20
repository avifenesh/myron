"""myron dflash2 {regen,train}: DFlash2 drafter data and fine-tuning."""

from __future__ import annotations

import sys

USAGE = """usage: myron dflash2 {regen,train} [options]

  regen   regenerate assistant turns with the target under its serving sampler
  train   fine-tune a DFlash2 export against the target (online vLLM teacher)

'myron dflash2 <command> --help' lists each command's options."""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    cmd, rest = argv[0], argv[1:]
    sys.argv = [f"myron dflash2 {cmd}", *rest]
    if cmd == "regen":
        from .regen import main as run
    elif cmd == "train":
        from .train import main as run
    else:
        print(USAGE, file=sys.stderr)
        return 2
    run()
    return 0
