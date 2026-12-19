#!/bin/bash
# Numbers for the upstream changes, each against main alone: short-cache laziness (one session, 8-bit KV) and
# the batched speculation stack (three sessions).
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/upstream; mkdir -p $O
cd $E
test -z "$(git status --porcelain --untracked-files=no)" || { echo DIRTY; exit 1; }
git branch -f tmp/main-short ac72c2f8 && git checkout -q tmp/main-short && git cherry-pick 7c88374c > /dev/null 2>&1 || { echo "short cherry-pick failed"; exit 2; }
git branch -f tmp/main-multi ac72c2f8 && git checkout -q tmp/main-multi
for c in 9682c5da df760395 46d5f0a2; do git cherry-pick $c > /dev/null 2>&1 || { echo "multi cherry-pick failed at $c"; exit 2; }; done
setg() { python3 $M/set_glimmer.py "$@" > /dev/null; }
serve() { name=$1; maxc=$2
  MAXC=$maxc MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --no-cache > $O/serve-$name.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done; }
stop() { kill $pid; wait $pid 2>/dev/null; }
setg turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false
one() { ref=$1; label=$2
  (cd $E && git checkout -q $ref && echo "== $(date '+%H:%M:%S') one session, $label $(git rev-parse --short HEAD)")
  serve one-$label 1
  python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel.jsonl --prompts $M/tasks.jsonl --runs 3 --max-tokens 384 > $O/tasks-$label.json 2> $O/tasks-$label.err
  tail -c 90 $O/tasks-$label.json; echo; python3 $M/mtp_stats.py $O/serve-one-$label.log; stop; }
three() { ref=$1; label=$2
  (cd $E && git checkout -q $ref && echo "== $(date '+%H:%M:%S') three sessions, $label $(git rev-parse --short HEAD)")
  serve three-$label 3
  python3 $M/conc_bench.py 8017 glimmer15 $M/tasks.jsonl --names python,essay,sql --rounds 3 --out $O/three-$label.json 2> $O/three-$label.err | tail -1
  python3 $M/mtp_stats.py $O/serve-three-$label.log; stop; }
one ac72c2f8 main
one tmp/main-short main-short
three ac72c2f8 main
three tmp/main-multi main-multi
(cd $E && git checkout -q serve/glimmer15-multi && echo "engine back on $(git branch --show-current)")
echo UPSTREAM-DONE
