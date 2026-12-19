#!/bin/bash
# serve v7 = v2 (routing, rows kernel, lazy layers, shared verify) + the reviewed heads of everything since.
# Repeats: three sessions at 988K with footprint per second; three on a 64K document, two fresh servers per layout;
# three short ones.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/v7; mkdir -p $O
$HOME/.local/bin/waitfor --grep 'STORE6-DONE' $M/store6_job.log --timeout 60m > /dev/null 2>&1
grep -q STORE6-DONE $M/store6_job.log || { echo "store6 did not finish: failed"; exit 1; }
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy: failed"; exit 1; fi
cd $E
test -z "$(git status --porcelain --untracked-files=no)" || { echo DIRTY; exit 1; }
P=$HOME/projects/omlx
git fetch -q $P +perf/vlm-drafter-multirow-plain:refs/tmp/multiplain +perf/batch-boundary-in-place:refs/tmp/boundary +perf/ssd-pending-bytes:refs/tmp/pending +fix/ssd-evicts-own-head:refs/tmp/ownhead +fix/ssd-staged-snapshot-space:refs/tmp/staged +perf/leave-no-copy-v2:refs/tmp/leave +perf/batch-join-per-layer:refs/tmp/join +perf/packed-batch-early-growth:refs/tmp/growth || { echo "fetch failed"; exit 1; }
git branch -f serve/glimmer15-v7 serve/glimmer15-v2 && git checkout -q serve/glimmer15-v7
pick() { for c in $(git rev-list --reverse $1); do
  if ! git cherry-pick --allow-empty --keep-redundant-commits $c > /dev/null 2>&1; then
    bad=$(git diff --name-only --diff-filter=U | grep -v "^tests/" || true)
    if [ -n "$bad" ]; then echo "SOURCE conflict failed at $c ($1): $bad"; git diff | head -60; exit 2; fi
    for f in $(git diff --name-only --diff-filter=U); do git checkout --ours -- $f && git add $f; done
    GIT_EDITOR=true git cherry-pick --continue > /dev/null 2>&1 || { echo "continue failed at $c"; exit 3; }
    echo "tests kept as they were at $(echo $c | cut -c1-8)"
  fi; done; }
pick 9c78331e..refs/tmp/multiplain; pick 9c78331e..refs/tmp/boundary
for r in pending ownhead staged leave join growth; do pick ac72c2f8..refs/tmp/$r; done
echo "engine $(git rev-parse --short HEAD)"
.venv/bin/python -m pytest tests/test_affine4.py tests/test_affine4_integration.py tests/test_turboquant.py tests/test_mlx_lm_mtp_patch.py tests/test_scheduler.py tests/test_paged_ssd_cache.py tests/test_prefix_cache.py -q 2>&1 | grep "^FAILED\|passed\|failed" | cut -c1-200
setg() { python3 $M/set_glimmer.py "$@" > /dev/null; }
setg dflash_enabled=true turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=false
serve() { name=$1; dir=$2; size=$3
  MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --paged-ssd-cache-dir $dir --paged-ssd-cache-max-size $size --hot-cache-max-size 0 --log-level info > $O/serve-$name.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
  ( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(footprint -p $spid 2>/dev/null | grep 'phys_footprint:' | tr -s ' ')" >> $O/footprint-$name.log; sleep 1; done ) &
  samp=$!; }
stop() { echo "peak $(footprint -p $spid 2>/dev/null | grep phys_footprint_peak | tr -s ' ') aborts $(grep -c Aborted $O/serve-$name.log) gpu-timeouts $(grep -c 'GPU Timeout' $O/serve-$name.log) parked $(grep -c 'batch parked' $O/serve-$name.log)"; kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null; }
show() { python3 -c "
import json, sys
r = json.load(open(sys.argv[1]))['rounds'][int(sys.argv[2]):]
e = sorted(x['decode_tok_s'] for q in r for x in q['each'] if x)
print(sys.argv[3], 'each tok/s: median', e[len(e)//2], 'worst', e[0], 'best', e[-1], 'answers', len(e))" "$@"; }
D=$HOME/.cache/glimmer15/ssd-cache-v7
echo "== $(date '+%H:%M:%S') three at 988K"
serve big $HOME/.cache/glimmer15/ssd-cache 70GB
for spec in "256 4" "700 2"; do set -- $spec
  python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 1100000 --session big-1100000 --sessions 3 --rounds $2 --max-tokens $1 --out $O/big-$1.json 2> $O/big-$1.err > /dev/null
  show $O/big-$1.json 0 "988K, $1 tokens:"; done
stop
for rep in 1 2; do for cfg in all skiplast; do
  if [ $cfg = all ]; then setg turboquant_skip_last=false; else setg turboquant_skip_last=true; fi
  rm -rf $HOME/.cache/glimmer15/ssd-cache-v7; mkdir -p $D
  echo "== $(date '+%H:%M:%S') 64K, $cfg, server $rep"
  serve doc-$cfg-$rep $D 10GB
  python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session v7-$cfg-$rep --phase first --max-tokens 256 --out $O/first-$cfg-$rep.json > /dev/null 2> $O/first.err
  sleep 10
  python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session v7-$cfg-$rep --sessions 3 --rounds 5 --out $O/doc-$cfg-$rep.json 2> $O/doc.err > /dev/null
  show $O/doc-$cfg-$rep.json 1 "64K $cfg:"
  python3 $M/conc_bench.py 8017 glimmer15 $M/tasks.jsonl --names python,essay,sql --rounds 3 --out $O/short-$cfg-$rep.json 2> $O/short.err | tail -1
  stop
done; done
rm -rf $HOME/.cache/glimmer15/ssd-cache-v7
setg turboquant_skip_last=false
echo V7-DONE
