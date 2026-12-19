#!/bin/bash
# Which change makes greedy text with the drafter differ from greedy text without it: engine by KV format.
set -u
M=$HOME/models/glimmer15; E=$HOME/opt/omlx-glimmer; O=$M/bisect; mkdir -p $O
setg() { python3 $M/set_glimmer.py "$@" > /dev/null; }
run() { ref=$1; label=$2; kv=$3; draft=$4
  (cd $E && git checkout -q $ref) || { echo "checkout $ref failed"; return; }
  if [ $kv = affine8 ]; then setg turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8; else setg turboquant_kv_enabled=false; fi
  if [ $draft = draft ]; then setg dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false; else setg dflash_enabled=false; fi
  MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --no-cache > $O/serve-$draft.$kv.$label.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  for i in 1 2 3; do curl -s -m 900 http://127.0.0.1:8017/v1/chat/completions -H "Content-Type: application/json" -d @$M/greedy-$i.json > $O/g-$i-$draft.$kv.$label.json; done
  kill $pid; wait $pid 2>/dev/null
  echo "== $(date '+%H:%M:%S') $draft.$kv.$label done"
}
run ac72c2f8 main native none
run ac72c2f8 main affine8 none
run ac72c2f8 main native draft
run ac72c2f8 main affine8 draft
run perf/verify-route-vs-stock route native draft
run perf/verify-route-vs-stock route affine8 draft
run serve/glimmer15 serve native draft
run serve/glimmer15 serve affine8 draft
(cd $E && git checkout -q serve/glimmer15 && echo "engine back on $(git branch --show-current)")
python3 $M/cmp_all.py $O
echo BISECT-DONE
