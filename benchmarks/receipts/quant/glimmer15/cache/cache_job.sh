#!/bin/bash
# What the prefix cache saves on a long prompt: cold, next turn, sibling task, repeat, then the same after a restart.
set -u
SIZE=${SIZE:-100000}
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; O=$M/cache; mkdir -p $O
SSD=$HOME/.cache/glimmer15/ssd-cache; mkdir -p $SSD
python3 $M/set_glimmer.py dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 > /dev/null
serve() {
  MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --paged-ssd-cache-dir $SSD --paged-ssd-cache-max-size 40GB --hot-cache-max-size 12GB > $O/serve-$1.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
}
fp() { footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s " " | tr "\n" ";"; }
serve first
grep -m1 "Mode:" $O/serve-first.log
echo "== $(date '+%H:%M:%S') up: $(fp)"
python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session cache-$SIZE --phase first --out $O/first-$SIZE.json 2> $O/first.err
echo "== $(date '+%H:%M:%S') first done: $(fp); ssd $(du -sh $SSD | cut -f1)"
kill $pid; wait $pid 2>/dev/null
echo "== $(date '+%H:%M:%S') stopped; ssd $(du -sh $SSD | cut -f1)"
serve restart
echo "== $(date '+%H:%M:%S') up again: $(fp)"
python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session cache-$SIZE --phase restart --out $O/restart-$SIZE.json 2> $O/restart.err
echo "== $(date '+%H:%M:%S') restart done: $(fp)"
tail -3 $O/first.err $O/restart.err | cut -c1-300
kill $pid; wait $pid 2>/dev/null
echo CACHE-DONE
