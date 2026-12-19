#!/bin/bash
# Whole-model verify forwards at depth, before and after: the serving engine as it is, then the same engine with
# the changed omlx/affine4.py swapped in (run_profile.py is the copy in this directory). One GPU job at a time;
# nothing may listen on port 8017.
set -u
S=$HOME/.cache/glimmer15/attn; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer
C=$HOME/projects/omlx.worktrees/affine-attn-rows
MODEL=$HOME/models/glimmer15/fit48-oq4e-g128
mkdir -p $S/out
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy"; exit 1; fi
for name in forward-before forward-after; do
  extra=""
  if [ $name = forward-after ]; then extra="--affine4 $C/omlx/affine4.py"; fi
  echo "== $(date '+%H:%M:%S') $name"
  PYTHONPATH=$E:$W $E/.venv/bin/python $S/run_profile.py $W/tools/quant/context_depth_profile.py $extra $MODEL --format affine8 \
    --depths 250000,1000000 --rows 9,3 --out $S/out/$name.json > $S/out/$name.log 2>&1
  echo "== $(date '+%H:%M:%S') $name exit $?"
done
echo "EXIT 0"
