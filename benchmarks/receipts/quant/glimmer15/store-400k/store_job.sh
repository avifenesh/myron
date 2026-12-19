#!/bin/bash
# The cache store at a size where it matters: a 400K-token session, the next turn sent right after the answer.
# serve v2 (before) against serve v3 (store bounded by bytes, the follow-up waits while the store progresses).
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/store400; mkdir -p $O
test -z "$(cd $E && git status --porcelain --untracked-files=no)" || { echo DIRTY; exit 1; }
python3 $M/set_glimmer.py turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=false dflash_enabled=true > /dev/null
for engine in serve/glimmer15-v2 serve/glimmer15-v3; do
  label=$(basename $engine)
  rm -rf $HOME/.cache/glimmer15/ssd-cache-store; mkdir -p $HOME/.cache/glimmer15/ssd-cache-store
  echo "disk free: $(df -g $HOME | tail -1 | awk '{print $4}') GB"
  (cd $E && git checkout -q $engine && echo "== $(date '+%H:%M:%S') $label $(git rev-parse --short HEAD)")
  MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --paged-ssd-cache-dir $HOME/.cache/glimmer15/ssd-cache-store --paged-ssd-cache-max-size 22GB --hot-cache-max-size 0 --log-level debug > $O/serve-$label.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
  ( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(footprint -p $spid 2>/dev/null | grep 'phys_footprint:' | tr -s ' ')" >> $O/footprint-$label.log; sleep 1; done ) &
  samp=$!
  # The next turn is the second request; a miss there would be a full second read, so it is capped.
  timeout_s=3600
  python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 443000 --session store400-$label --phase first --max-tokens 128 --timeout $timeout_s --out $O/first-$label.json 2> $O/first-$label.err | cut -c1-260 &
  probe=$!
  while kill -0 $probe 2>/dev/null; do
    if grep -q "re-prefills" $O/serve-$label.log; then echo "MISS: $(grep -m1 're-prefills' $O/serve-$label.log | cut -c1-260)"; pkill -P $probe 2>/dev/null; kill $probe 2>/dev/null; break; fi
    sleep 5
  done
  wait $probe 2>/dev/null
  grep -h "Submitted async store_cache\|Stored cache for\|Deferring admission\|Timed out cache freshness\|Completed cache freshness\|Cache miss for\|using 0 valid\|reconstruction failed\|Prefix cache restore\|re-prefills" $O/serve-$label.log | cut -c1-260 | head -12
  kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null
done
rm -rf $HOME/.cache/glimmer15/ssd-cache-store
python3 -c "
import json, os
p = os.path.expanduser('~/.omlx-glimmer/settings.json')
d = json.load(open(p)); d.setdefault('server', {})['log_level'] = 'info'
json.dump(d, open(p, 'w'), indent=2)"
(cd $E && git checkout -q serve/glimmer15-v4)
echo STORE400-DONE
