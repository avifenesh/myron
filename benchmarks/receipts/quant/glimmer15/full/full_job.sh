#!/bin/bash
# One full-context session on the 48 GB candidate: about 1M prompt tokens, 8-bit KV, drafter on. Footprint every 30 s.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; O=$M/full; mkdir -p $O
python3 $M/set_glimmer.py dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 > /dev/null
MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --no-cache > $O/serve.log 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 90); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
fp() { footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s " " | tr "\n" ";"; }
python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel-v2.jsonl --sizes 200 --runs 1 --no-warmup --max-tokens 32 > $O/warm.json 2> $O/warm.err
echo "== $(date '+%H:%M:%S') loaded: $(fp)"
( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(fp)" >> $O/footprint.log; sleep 30; done ) &
samp=$!
python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel-v2.jsonl --sizes 1100000 --domain prose --runs 1 --no-warmup --max-tokens 256 --timeout 43200 > $O/prose.json 2> $O/prose.err
echo "== $(date '+%H:%M:%S') done: $(fp)"
cut -c1-400 $O/prose.json; tail -2 $O/prose.err | cut -c1-300
python3 $M/mtp_stats.py $O/serve.log 2>&1 | tail -2
kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null
echo FULL-DONE
