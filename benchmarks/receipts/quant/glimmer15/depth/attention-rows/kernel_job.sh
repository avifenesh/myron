#!/bin/bash
# The int8 attention kernel per layer, before and after the rows kernel: the engine at main, then the change, each
# in its own process doing the same work, then the change again timing both kernels in one process with the
# equality checks. One GPU job at a time; nothing may listen on port 8017.
set -u
S=$HOME/.cache/glimmer15/attn; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219
MAIN=$HOME/opt/omlx-glimmer; CHANGE=$HOME/projects/omlx.worktrees/affine-attn-rows
mkdir -p $S/out
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy"; exit 1; fi
bench() {  # bench NAME ENGINE [both-kernels]
  echo "== $(date '+%H:%M:%S') $1"
  PYTHONPATH=$2 $MAIN/.venv/bin/python $W/tools/quant/affine_attention_bench.py 100000,250000,500000,1000000 1,2,3,6,9 \
    $S/out/$1.json ${3:-} > $S/out/$1.log 2>&1
  echo "== $(date '+%H:%M:%S') $1 exit $?"
}
bench kernel-main $MAIN
bench kernel-change $CHANGE
bench kernel-change-both $CHANGE both-kernels
echo "EXIT 0"
