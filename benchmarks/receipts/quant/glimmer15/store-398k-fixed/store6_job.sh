#!/bin/bash
# The 398K-token store again, same free disk as the run that lost its head: serve v6 = v5 without the freshness
# change, plus the staged-snapshot release, the tail-first eviction (and the pending-bytes bound already in v5).
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/store6; mkdir -p $O
$HOME/.local/bin/waitfor --grep 'MEM-DONE' $M/mem_job.log --timeout 120m > /dev/null 2>&1 || { grep -q MEM-DONE $M/mem_job.log || { echo "mem job did not finish: failed"; exit 1; }; }
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy: failed"; exit 1; fi
cd $E
test -z "$(git status --porcelain --untracked-files=no)" || { echo DIRTY; exit 1; }
git fetch -q $HOME/projects/omlx fix/ssd-evicts-own-head:refs/tmp/ownhead fix/ssd-staged-snapshot-space:refs/tmp/staged || { echo "fetch failed"; exit 1; }
git branch -f serve/glimmer15-v6 serve/glimmer15-v5 && git checkout -q serve/glimmer15-v6
fresh=$(git log --format=%h --grep='keep the cache freshness wait while the store progresses' -1)
git revert --no-edit $fresh > /dev/null 2>&1 || { echo "revert of $fresh failed"; exit 2; }
for ref in refs/tmp/ownhead refs/tmp/staged; do for c in $(git rev-list --reverse ac72c2f8..$ref); do
  git cherry-pick $c > /dev/null 2>&1 || { echo "cherry-pick failed at $c: $(git diff --name-only --diff-filter=U | tr '\n' ' ')"; exit 2; }
done; done
echo "engine $(git rev-parse --short HEAD)"
.venv/bin/python -m pytest tests/test_paged_ssd_cache.py tests/test_prefix_cache.py tests/test_scheduler.py tests/test_boundary_snapshot_store.py -q 2>&1 | tail -1
rm -rf $HOME/.cache/glimmer15/ssd-cache-store; rm -f $HOME/.cache/glimmer15/ballast
mkdir -p $HOME/.cache/glimmer15/ssd-cache-store
free=$(df -g $HOME | tail -1 | awk '{print $4}'); extra=$((free - 30))
if [ $extra -gt 0 ]; then mkfile "$extra"g $HOME/.cache/glimmer15/ballast; fi
echo "disk free before: $free GB, after the ballast: $(df -g $HOME | tail -1 | awk '{print $4}') GB"
MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --paged-ssd-cache-dir $HOME/.cache/glimmer15/ssd-cache-store --paged-ssd-cache-max-size 22GB --hot-cache-max-size 0 --log-level debug > $O/serve.log 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(footprint -p $spid 2>/dev/null | grep 'phys_footprint:' | tr -s ' ') free=$(df -m $HOME | tail -1 | awk '{print $4}')MB" >> $O/footprint.log; sleep 1; done ) &
samp=$!
python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 443000 --session store400-glimmer15-v6 --phase first --max-tokens 128 --timeout 3600 --out $O/first.json > $O/probe.log 2> $O/probe.err &
probe=$!
for i in $(seq 1 700); do
  kill -0 $probe 2>/dev/null || break
  if grep -q "re-prefills" $O/serve.log; then echo "MISS: $(grep -m1 're-prefills' $O/serve.log | cut -c1-260)"; kill $probe; break; fi
  sleep 5
done
wait $probe 2>/dev/null
cut -c1-260 $O/probe.log
grep -h "Submitted async store_cache\|Stored cache for\|Cache hit for\|Failed to load block\|reconstruction failed\|Prefix cache restore\|SSD cache is full\|SSD cache evicted\|write queue saturated" $O/serve.log | cut -c1-230 | head -14
kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null
rm -f $HOME/.cache/glimmer15/ballast
python3 $M/store6_sum.py
echo STORE6-DONE
