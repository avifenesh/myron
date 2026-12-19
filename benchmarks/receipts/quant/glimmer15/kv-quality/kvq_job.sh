#!/bin/bash
# 8-bit KV against native KV on real text, 65,536 tokens in 2,048-token chunks.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/kvq; mkdir -p $O
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy"; exit 1; fi
(cd $E && git rev-parse --short HEAD && git branch --show-current)
PYTHONPATH=$E:$W $E/.venv/bin/python $W/tools/quant/kv_quality.py $M/fit48-oq4e-g128 $M/gate/panel-v2.jsonl --tokens 65536 --out $O/kv-quality-65536.json > $O/kv-quality.log 2>&1
echo "exit $?"; tail -1 $O/kv-quality.log | cut -c1-600
echo KVQ-DONE
