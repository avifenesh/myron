#!/bin/bash
# The combined engine on the real server: greedy identity with and without the drafter, eight sampled tasks, then
# a long cached prompt with the SSD cache on, decode before and after the rows kernel.
set -u
SIZE=${SIZE:-280000}
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/srv; mkdir -p $O
SSD=$HOME/.cache/glimmer15/ssd-cache
PY=python3
setg() { $PY $M/set_glimmer.py "$@" > /dev/null; }
serve() { name=$1; shift
  MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh "$@" > $O/serve-$name.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1); }
stop() { kill $pid; wait $pid 2>/dev/null; }
fp() { footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s " " | tr "\n" ";"; }
greedy() { for i in 1 2 3; do curl -s -m 900 http://127.0.0.1:8017/v1/chat/completions -H "Content-Type: application/json" -d @$M/greedy-$i.json > $O/greedy-$i-$1.json; done; }
CACHE="--paged-ssd-cache-dir $SSD --paged-ssd-cache-max-size 70GB --hot-cache-max-size 0"
(cd $E && git checkout -q serve/glimmer15 && echo "engine $(git rev-parse --short HEAD) $(git branch --show-current)")
setg dflash_enabled=false turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8
echo "== $(date '+%H:%M:%S') A1 greedy, no drafter"
serve nodraft --no-cache; greedy none; stop
setg dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false
echo "== $(date '+%H:%M:%S') A2 greedy with the drafter, then tasks"
serve draft --no-cache; greedy draft
$PY $M/cmp_greedy2.py $O
$PY $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel.jsonl --prompts $M/tasks.jsonl --runs 3 --max-tokens 384 > $O/tasks.json 2> $O/tasks.err
tail -c 90 $O/tasks.json; echo; $PY $M/mtp_stats.py $O/serve-draft.log; echo "loaded: $(fp)"
stop
echo "== $(date '+%H:%M:%S') B1 cold $SIZE with the SSD cache"
rm -rf $HOME/.cache/glimmer15/ssd-cache; mkdir -p $SSD
serve cache1 $CACHE
$PY $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session srv-$SIZE --phase first --max-tokens 256 --out $O/first-$SIZE.json 2> $O/first.err
echo "first done: $(fp); ssd $(du -sh $SSD | cut -f1)"
stop
echo "== $(date '+%H:%M:%S') B2 restart, then decode at depth (after)"
serve cache2 $CACHE
$PY $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session srv-$SIZE --phase restart --max-tokens 256 --out $O/restart-$SIZE.json 2> $O/restart.err
$PY $M/depth_decode.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session srv-$SIZE --runs 5 --out $O/decode-after-$SIZE.json 2> $O/decode-after.err
$PY $M/mtp_stats.py $O/serve-cache2.log; echo "after: $(fp)"
stop
echo "== $(date '+%H:%M:%S') B3 decode at depth (before: routing fix only)"
(cd $E && git checkout -q perf/verify-route-vs-stock && echo "engine $(git rev-parse --short HEAD) $(git branch --show-current)")
serve cache3 $CACHE
$PY $M/depth_decode.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session srv-$SIZE --runs 5 --out $O/decode-before-$SIZE.json 2> $O/decode-before.err
$PY $M/mtp_stats.py $O/serve-cache3.log
stop
(cd $E && git checkout -q serve/glimmer15 && echo "engine back on $(git branch --show-current)")
tail -2 $O/first.err $O/restart.err $O/decode-after.err $O/decode-before.err | cut -c1-300
echo SRV-DONE
