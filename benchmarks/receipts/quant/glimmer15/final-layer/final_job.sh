#!/bin/bash
# A prefill chunk at depth with and without the last layer's cache marked, same engine and process conditions.
set -u
S=$HOME/.cache/glimmer15/final; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer
MODEL=$HOME/models/glimmer15/fit48-oq4e-g128
mkdir -p $S
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy"; exit 1; fi
(cd $E && git rev-parse --short HEAD && git branch --show-current)
for name in eager lazy eager2 lazy2; do
  flag=""; case $name in lazy*) flag="--final-layer";; esac
  echo "== $(date '+%H:%M:%S') $name"
  PYTHONPATH=$E:$W $E/.venv/bin/python $W/tools/quant/context_depth_profile.py $MODEL --format affine8 --depths 250000,1000000 --rows 9 --runs 3 --step-runs 2 --out $S/$name.json $flag > $S/$name.log 2>&1
  echo "== $(date '+%H:%M:%S') $name exit $?"
done
echo FINAL-DONE
