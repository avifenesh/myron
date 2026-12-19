#!/bin/bash
# Three sessions on the stored 988K-token document with the leave fix on top of v4, footprint every second.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/v5; mkdir -p $O
SSD=$HOME/.cache/glimmer15/ssd-cache
$HOME/.local/bin/waitfor --grep 'STORE400-DONE' $M/store_job.log --timeout 90m > /dev/null 2>&1 || { grep -q STORE400-DONE $M/store_job.log || { echo "store job did not finish: failed"; exit 1; }; }
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy: failed"; exit 1; fi
cd $E
test -z "$(git status --porcelain --untracked-files=no)" || { echo DIRTY; exit 1; }
git fetch -q $HOME/projects/omlx perf/leave-no-copy-v2:refs/tmp/leave
git branch -f serve/glimmer15-v5 serve/glimmer15-v4 && git checkout -q serve/glimmer15-v5
for c in $(git rev-list --reverse ac72c2f8..refs/tmp/leave); do
  if ! git cherry-pick $c > /dev/null 2>&1; then
    bad=$(git diff --name-only --diff-filter=U | grep -v "^tests/" || true)
    if [ -n "$bad" ]; then echo "SOURCE conflict failed at $c: $bad"; exit 2; fi
    for f in $(git diff --name-only --diff-filter=U); do git checkout --ours -- $f && git add $f; done
    GIT_EDITOR=true git cherry-pick --continue > /dev/null 2>&1 || { echo "continue failed at $c"; exit 3; }
    echo "test file conflict: serving branch keeps its own"
  fi
done
echo "engine $(git rev-parse --short HEAD) $(git log -1 --format=%s)"
.venv/bin/python -m pytest tests/test_affine4.py tests/test_affine4_integration.py tests/test_turboquant.py tests/test_mlx_lm_mtp_patch.py tests/test_scheduler.py -q 2>&1 | tail -1
python3 $M/set_glimmer.py turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=false dflash_enabled=true > /dev/null
echo "== $(date '+%H:%M:%S') three sessions at 988K"
MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --paged-ssd-cache-dir $SSD --paged-ssd-cache-max-size 70GB --hot-cache-max-size 0 --log-level info > $O/serve.log 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(footprint -p $spid 2>/dev/null | grep 'phys_footprint:' | tr -s ' ')" >> $O/footprint.log; sleep 1; done ) &
samp=$!
for spec in "256 3" "700 2"; do
  set -- $spec
  echo "-- $(date '+%H:%M:%S') $1 tokens, $2 rounds"
  python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 1100000 --session big-1100000 --sessions 3 --rounds $2 --max-tokens $1 --out $O/three-$1.json 2> $O/three-$1.err | cut -c1-640
  echo "process peak so far: $(footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s ' ' | tr '\n' ';')"
done
echo "aborts: $(grep -c 'Aborted' $O/serve.log) gpu timeouts: $(grep -c 'GPU Timeout' $O/serve.log)"
grep "Memory pressure level" $O/serve.log | cut -c1-190 | head -8
python3 $M/mtp_stats.py $O/serve.log
kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null
python3 - <<'EOF'
import os, re
g = []
for l in open(os.path.expanduser("~/models/glimmer15/v5/footprint.log")):
    m = re.match(r"(\S+) .*phys_footprint: ([\d.]+) (GB|MB)", l)
    if m: g.append(float(m[2]) / (1 if m[3] == "GB" else 1024))
print("sampled max", max(g), "GB; seconds at or above:", {t: sum(x >= t for x in g) for t in (40, 42, 44, 46, 48, 52)}, "samples", len(g))
EOF
echo V5-DONE
