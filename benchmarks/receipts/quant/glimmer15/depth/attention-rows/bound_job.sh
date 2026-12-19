#!/bin/bash
# What bounds the chunked int8 attention kernel: edited copies of the engine's kernel header on the engine at main
# (kernel_bound.py is the copy in this directory). One GPU job at a time; nothing may listen on port 8017.
set -u
S=$HOME/.cache/glimmer15/attn; E=$HOME/opt/omlx-glimmer
mkdir -p $S/out
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy"; exit 1; fi
echo "== $(date '+%H:%M:%S') kernel-bound"
PYTHONPATH=$E $E/.venv/bin/python $S/kernel_bound.py 262144,1048576 $S/out/kernel-bound.json > $S/out/kernel-bound.log 2>&1
echo "== $(date '+%H:%M:%S') kernel-bound exit $?"
echo "EXIT 0"
