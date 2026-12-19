#!/bin/bash
# 988K again on the final serving build, stopped if its tests fail; then 8-bit KV scored through the decode kernels.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/final; mkdir -p $O
$HOME/.local/bin/waitfor --grep 'UPSTREAM4-DONE' $M/upstream4_job.log --timeout 60m > /dev/null 2>&1
grep -q UPSTREAM4-DONE $M/upstream4_job.log || { echo "JOB-STOPPED: upstream4 not done"; exit 1; }
cd $E; test -z "$(git status --porcelain --untracked-files=no)" || { echo "JOB-STOPPED: dirty"; exit 1; }
git checkout -q serve/glimmer15-v7; echo "engine $(git rev-parse --short HEAD) $(git log -1 --format=%s)"
.venv/bin/python -m pytest tests/test_affine4.py tests/test_affine4_integration.py tests/test_turboquant.py tests/test_mlx_lm_mtp_patch.py tests/test_scheduler.py tests/test_paged_ssd_cache.py tests/test_prefix_cache.py -q > $O/tests.log 2>&1 || { echo "JOB-STOPPED: $(tail -1 $O/tests.log)"; exit 1; }
tail -1 $O/tests.log
python3 $M/set_glimmer.py dflash_enabled=true turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=false > /dev/null
MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --paged-ssd-cache-dir $HOME/.cache/glimmer15/ssd-cache --paged-ssd-cache-max-size 70GB --hot-cache-max-size 0 --log-level info > $O/serve.log 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(footprint -p $spid 2>/dev/null | grep 'phys_footprint:' | tr -s ' ')" >> $O/footprint.log; sleep 1; done ) & samp=$!
for spec in "256 4" "700 2"; do set -- $spec
  python3 $W/tools/quant/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 1100000 --session big-1100000 --sessions 3 --rounds $2 --max-tokens $1 --out $O/big-$1.json > /dev/null 2> $O/big-$1.err; echo "$1 tokens exit $?"; done
echo "peak $(footprint -p $spid 2>/dev/null | grep phys_footprint_peak | tr -s ' ') aborts $(grep -c Aborted $O/serve.log) gpu-timeouts $(grep -c 'GPU Timeout' $O/serve.log)"
kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null
PYTHONPATH=$E:$W $E/.venv/bin/python $W/tools/quant/kv_quality.py $M/fit48-oq4e-g128 $M/gate/panel-v2.jsonl --tokens 16384 --chunk 8 --out $O/kv-decode-16384.json > $O/kv-decode.log 2>&1; echo "kv decode exit $?"; tail -1 $O/kv-decode.log | cut -c1-400
python3 $M/medians.py
echo FINAL-RUN-DONE
