#!/bin/bash
# The serving branch with the review fixes: one session, three sessions at short and at 64K context, and the
# verify forward at 1M tokens.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/v2; mkdir -p $O
SSD=$HOME/.cache/glimmer15/ssd-cache-v2
setg() { python3 $M/set_glimmer.py "$@" > /dev/null; }
serve() { name=$1; maxc=$2; shift 2
  MAXC=$maxc MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh "$@" > $O/serve-$name.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1); }
stop() { kill $pid; wait $pid 2>/dev/null; }
fp() { footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s " " | tr "\n" ";"; }
(cd $E && git checkout -q serve/glimmer15-v2 && echo "engine $(git rev-parse --short HEAD) $(git branch --show-current)")
setg turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false
echo "== $(date '+%H:%M:%S') one session"
serve one 1 --no-cache
python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel.jsonl --prompts $M/tasks.jsonl --runs 3 --max-tokens 384 > $O/tasks.json 2> $O/tasks.err
tail -c 90 $O/tasks.json; echo; python3 $M/mtp_stats.py $O/serve-one.log; stop
echo "== $(date '+%H:%M:%S') three sessions, short"
serve three 3 --no-cache
python3 $M/conc_bench.py 8017 glimmer15 $M/tasks.jsonl --names python,essay,sql --rounds 3 --out $O/three.json 2> $O/three.err | tail -1
python3 $M/mtp_stats.py $O/serve-three.log; echo "footprint: $(fp)"; stop
echo "== $(date '+%H:%M:%S') three sessions on a 64K document"
rm -rf $HOME/.cache/glimmer15/ssd-cache-v2; mkdir -p $SSD
serve doc 3 --paged-ssd-cache-dir $SSD --paged-ssd-cache-max-size 20GB --hot-cache-max-size 0
python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session v2-70000 --phase first --max-tokens 256 --out $O/first-70000.json 2> $O/first.err | tail -4 | cut -c1-230
sleep 20
python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session v2-70000 --sessions 3 --rounds 3 --out $O/three-70000.json 2> $O/three-70000.err | cut -c1-600
python3 $M/mtp_stats.py $O/serve-doc.log; echo "footprint: $(fp)"; stop
rm -rf $HOME/.cache/glimmer15/ssd-cache-v2
echo "== $(date '+%H:%M:%S') verify forward at 1M tokens"
PYTHONPATH=$E:$W $E/.venv/bin/python $W/tools/quant/context_depth_profile.py $M/fit48-oq4e-g128 --format affine8 --depths 1000000 --rows 9,3 --runs 2 --step-runs 8 --final-layer --out $O/forward-1m.json > $O/forward-1m.log 2>&1
python3 -c "
import json
r = json.load(open('$O/forward-1m.json'))['depths']['1000000']
print({k: round(r[k]['total_ms'], 1) for k in ('prefill', 'verify9', 'verify3', 'step1')})"
echo V2-DONE
