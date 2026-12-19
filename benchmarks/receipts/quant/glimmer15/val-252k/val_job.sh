#!/bin/bash
# 1. Plain KV on a 64K document, three sessions: the routing change alone against the routing change plus the
#    batched speculation stack.
# 2. A 252K-token session with the SSD cache on, debug logs and footprint every second: the serving branch
#    against the serving branch plus the cache store fixes and the in-place boundary step.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/val; mkdir -p $O
cd $E
test -z "$(git status --porcelain --untracked-files=no)" || { echo DIRTY; exit 1; }
git fetch -q $HOME/projects/omlx perf/batch-boundary-in-place:refs/tmp/boundary perf/ssd-pending-bytes:refs/tmp/pending fix/cache-freshness-wait-progress:refs/tmp/fresh perf/vlm-drafter-multirow:refs/tmp/multi
git branch -f tmp/route-multi perf/verify-route-vs-stock && git checkout -q tmp/route-multi
for c in $(git rev-list --reverse ac72c2f8..refs/tmp/multi); do git cherry-pick $c > /dev/null 2>&1 || { echo "route-multi cherry-pick failed at $c"; exit 2; }; done
git branch -f serve/glimmer15-v3 serve/glimmer15-v2 && git checkout -q serve/glimmer15-v3
for c in $(git rev-list --reverse refs/tmp/multi..refs/tmp/boundary) $(git rev-list --reverse ac72c2f8..refs/tmp/pending) $(git rev-list --reverse ac72c2f8..refs/tmp/fresh); do
  git cherry-pick $c > /dev/null 2>&1 || { echo "v3 cherry-pick failed at $c: $(git diff --name-only --diff-filter=U | tr '\n' ' ')"; exit 2; }
done
git log --oneline serve/glimmer15-v2..serve/glimmer15-v3 | cat
.venv/bin/python -m pytest tests/test_mlx_lm_mtp_patch.py tests/test_paged_ssd_cache.py -q 2>&1 | tail -1
setg() { python3 $M/set_glimmer.py "$@" > /dev/null; }
serve() { name=$1; shift
  MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh "$@" > $O/serve-$name.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
  ( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(footprint -p $spid 2>/dev/null | grep "phys_footprint:" | tr -s ' ')" >> $O/footprint-$name.log; sleep 1; done ) &
  samp=$!; }
stop() { kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null; }
fp() { footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s " " | tr "\n" ";"; }
setg dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false turboquant_kv_enabled=false turboquant_skip_last=true
SSD=$HOME/.cache/glimmer15/ssd-cache-val
rm -rf $HOME/.cache/glimmer15/ssd-cache-val; mkdir -p $SSD
for engine in perf/verify-route-vs-stock tmp/route-multi; do
  label=$(basename $engine)
  (cd $E && git checkout -q $engine && echo "== $(date '+%H:%M:%S') plain KV, 64K, $label $(git rev-parse --short HEAD)")
  serve plain-$label --paged-ssd-cache-dir $SSD --paged-ssd-cache-max-size 20GB --hot-cache-max-size 0 --log-level info
  if [ $label = verify-route-vs-stock ]; then
    python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session val-plain --phase first --max-tokens 256 --out $O/first-plain.json 2> $O/first-plain.err | tail -1 | cut -c1-200
    sleep 15
  fi
  python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session val-plain --sessions 3 --rounds 4 --out $O/doc-plain-$label.json 2> $O/doc-plain-$label.err > /dev/null
  python3 -c "
import json
r = json.load(open('$O/doc-plain-$label.json'))['rounds'][1:]
each = sorted(x['decode_tok_s'] for row in r for x in row['each'])
print('64K doc, three sessions: each tok/s median', each[len(each)//2], 'best', each[-1])"
  grep -c "batch parked" $O/serve-plain-$label.log; python3 $M/mtp_stats.py $O/serve-plain-$label.log
  stop
done
rm -rf $HOME/.cache/glimmer15/ssd-cache-val
setg turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=false
for engine in serve/glimmer15-v2 serve/glimmer15-v3; do
  label=$(basename $engine)
  rm -rf $HOME/.cache/glimmer15/ssd-cache-val; mkdir -p $SSD
  (cd $E && git checkout -q $engine && echo "== $(date '+%H:%M:%S') 252K with the cache, $label $(git rev-parse --short HEAD)")
  serve cache-$label --paged-ssd-cache-dir $SSD --paged-ssd-cache-max-size 20GB --hot-cache-max-size 0 --log-level debug
  python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 280000 --session val-$label --phase first --max-tokens 256 --out $O/first-$label.json 2> $O/first-$label.err | cut -c1-260
  echo "after turns: $(fp)"
  sleep 20
  python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 280000 --session val-$label --sessions 3 --rounds 2 --out $O/three-$label.json 2> $O/three-$label.err | cut -c1-700
  echo "three sessions: $(fp)"
  grep -h "Submitted async store_cache\|Stored cache for\|Deferring admission\|Timed out cache freshness\|Completed cache freshness\|Prefix cache restore\|re-prefills\|write queue saturated" $O/serve-cache-$label.log | cut -c1-230 | head -40
  python3 $M/mtp_stats.py $O/serve-cache-$label.log
  stop
done
rm -rf $HOME/.cache/glimmer15/ssd-cache-val
python3 -c "
import json, os
p = os.path.expanduser('~/.omlx-glimmer/settings.json')
d = json.load(open(p)); d.setdefault('server', {})['log_level'] = 'info'
json.dump(d, open(p, 'w'), indent=2)"
(cd $E && git checkout -q serve/glimmer15-v3 && echo "engine on $(git branch --show-current)")
echo VAL-DONE
