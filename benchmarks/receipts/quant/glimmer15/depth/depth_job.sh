#!/bin/bash
# The depth profile of the 48 GB build, as run: one process per KV format and depth list, one GPU job at a time.
# Nothing may listen on port 8017 and no other model process may run. Outputs land in $S/out; the receipts are
# copies named profile-*, check-* and experiments-*.
set -u
S=$HOME/.cache/glimmer15/depth; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer
MODEL=$HOME/models/glimmer15/fit48-oq4e-g128
mkdir -p $S/out
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy"; exit 1; fi
profile() {  # profile NAME FORMAT DEPTHS [tool arguments]
  name=$1; fmt=$2; depths=$3; shift 3
  echo "== $(date '+%H:%M:%S') $name"
  PYTHONPATH=$E:$W $E/.venv/bin/python $W/tools/quant/context_depth_profile.py $MODEL --format $fmt --depths $depths --out $S/out/$name.json "$@" > $S/out/$name.log 2>&1
  echo "== $(date '+%H:%M:%S') $name exit $?"
}
# Times by depth, format and component.
profile profile-affine8 affine8 0,50000,100000,250000,500000,1000000
profile profile-native-to-250k native 0,50000,100000,250000
profile profile-native-500k-1m native 500000,1000000
# The fabricated caches against a real prefill of the same length.
for fmt in affine8 native; do
  profile check-real-$fmt $fmt 20480 --real-depths 20480
  profile check-fabricated-$fmt $fmt 20480
done
# Candidate changes on one global layer.
for fmt in affine8 native; do
  profile experiments-$fmt $fmt 250000,1000000 --experiments --long-experiment-depths 250000 --runs 2 --step-runs 6
done
echo DEPTH-DONE
