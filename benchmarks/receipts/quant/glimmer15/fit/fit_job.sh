#!/bin/bash
# 48 GB fit: the 5-bit build with the drafter and 8-bit KV, three sessions at once. Footprint at load, then sampled every 10 s.
# usage: fit_job.sh SIZE
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; O=$M/fit; mkdir -p $O
size=$1
python3 $M/set_glimmer.py dflash_enabled=true dflash_draft_model="\"$M/drafter-g64-bf16\"" dflash_draft_quant_enabled=false turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 > /dev/null
MAXC=3 MODEL_DIR=$M/oq5e nohup $M/serve_glimmer.sh --no-cache > $O/serve-$size.log 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 90); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
fp() { footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s " " | tr "\n" ";"; }
python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel.jsonl --sizes 200 --runs 1 --no-warmup --max-tokens 32 > $O/warm-$size.json 2> $O/warm-$size.err
echo "== $(date '+%H:%M:%S') loaded: $(fp)"
( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(fp)" >> $O/footprint-$size.log; sleep 10; done ) &
samp=$!
for d in prose code multilingual; do
  python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel-v2.jsonl --sizes $size --domain $d --runs 1 --no-warmup --max-tokens 256 > $O/$d-$size.json 2> $O/$d-$size.err &
done
wait %2 %3 %4 2>/dev/null
wait $(jobs -p | grep -v -e "^$pid$" -e "^$samp$") 2>/dev/null
echo "== $(date '+%H:%M:%S') three sessions done: $(fp)"
for d in prose code multilingual; do cut -c1-300 $O/$d-$size.json; tail -1 $O/$d-$size.err | cut -c1-200; done
echo "peak: $(sort -t: -k4 $O/footprint-$size.log | grep -o 'phys_footprint: [0-9.]* [A-Z]*' | sort -k2 -n | tail -1)"
python3 $M/mtp_stats.py $O/serve-$size.log 2>&1 | tail -6
grep -i -E "concurren|batch|single.row|queue" $O/serve-$size.log | grep -v -E "GET |POST " | tail -8 | cut -c1-220
kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null
echo FIT-DONE
