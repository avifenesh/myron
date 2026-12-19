#!/bin/bash
# Three sessions on the stored 988K-token document, footprint every second: serve v3 against v3 plus the join and
# growth memory branches. 256-token answers, then 700-token answers so the batch outgrows its buffer.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/v4; mkdir -p $O
SSD=$HOME/.cache/glimmer15/ssd-cache
cd $E
test -z "$(git status --porcelain --untracked-files=no)" || { echo DIRTY; exit 1; }
git fetch -q $HOME/projects/omlx perf/batch-join-per-layer:refs/tmp/join perf/packed-batch-early-growth:refs/tmp/growth
git branch -f serve/glimmer15-v4 serve/glimmer15-v3 && git checkout -q serve/glimmer15-v4
for ref in refs/tmp/join refs/tmp/growth; do
  for c in $(git rev-list --reverse ac72c2f8..$ref); do
    if ! git cherry-pick $c > /dev/null 2>&1; then
      bad=$(git diff --name-only --diff-filter=U | grep -v "^tests/" || true)
      if [ -n "$bad" ]; then echo "SOURCE conflict failed at $c: $bad"; exit 2; fi
      echo "test conflict at $c in $(git diff --name-only --diff-filter=U | tr '\n' ' '): serving branch keeps its own file"
      for f in $(git diff --name-only --diff-filter=U); do git checkout --ours -- $f && git add $f; done
      GIT_EDITOR=true git cherry-pick --continue > /dev/null 2>&1 || { echo "continue failed at $c"; exit 3; }
    fi
  done
done
git log --oneline serve/glimmer15-v3..HEAD | cat
.venv/bin/python -m pytest tests/test_affine4.py tests/test_affine4_integration.py tests/test_turboquant.py tests/test_mlx_lm_mtp_patch.py tests/test_vlm_batch_kv_capacity.py -q 2>&1 | tail -1
python3 $M/set_glimmer.py turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=false dflash_enabled=true > /dev/null
for engine in serve/glimmer15-v3 serve/glimmer15-v4; do
  label=$(basename $engine)
  (cd $E && git checkout -q $engine && echo "== $(date '+%H:%M:%S') $label $(git rev-parse --short HEAD)")
  MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --paged-ssd-cache-dir $SSD --paged-ssd-cache-max-size 70GB --hot-cache-max-size 0 --log-level info > $O/serve-$label.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
  ( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(footprint -p $spid 2>/dev/null | grep 'phys_footprint:' | tr -s ' ')" >> $O/footprint-$label.log; sleep 1; done ) &
  samp=$!
  for tok in 256 700; do
    echo "-- $(date '+%H:%M:%S') $tok tokens"
    python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 1100000 --session big-1100000 --sessions 3 --rounds 2 --max-tokens $tok --out $O/three-$label-$tok.json 2> $O/three-$label-$tok.err | cut -c1-640
    echo "peak so far: $(footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s ' ' | tr '\n' ';')"
  done
  grep -c "Restore pool flush cleared" $O/serve-$label.log
  grep -i "abort\|Memory pressure\|watermark" $O/serve-$label.log | cut -c1-200 | head -5
  python3 $M/mtp_stats.py $O/serve-$label.log
  kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null
done
echo V4-DONE
