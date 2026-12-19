#!/bin/bash
# Where the memory of three 988K-token sessions goes: MLX live bytes, pooled bytes and process footprint, per second,
# after loading, with one, two and three sessions decoding.
set -u
M=$HOME/models/glimmer15; E=$HOME/opt/omlx-glimmer; O=$M/mem; mkdir -p $O; rm -f $O/mlx.log $O/footprint.log
$HOME/.local/bin/waitfor --grep 'UPSTREAM3-DONE' $M/upstream3_job.log --timeout 90m > /dev/null 2>&1 || { grep -q UPSTREAM3-DONE $M/upstream3_job.log || { echo "upstream3 did not finish: failed"; exit 1; }; }
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy: failed"; exit 1; fi
(cd $E && git checkout -q serve/glimmer15-v5 && echo "engine $(git rev-parse --short HEAD)")
python3 $M/set_glimmer.py turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=false dflash_enabled=true > /dev/null
ln -sfn $M/fit48-oq4e-g128 $HOME/models/omlx-serve-glimmer/glimmer15
(cd $E && MEMLOG=$O/mlx.log nohup .venv/bin/python $M/omlx_memwrap.py serve --base-path $HOME/.omlx-glimmer --model-dir $HOME/models/omlx-serve-glimmer --port 8017 --max-concurrent-requests 3 --memory-guard aggressive --paged-ssd-cache-dir $HOME/.cache/glimmer15/ssd-cache --paged-ssd-cache-max-size 70GB --hot-cache-max-size 0 --log-level info) > $O/serve.log 2>&1 < /dev/null &
for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
( while kill -0 $spid 2>/dev/null; do echo "$(date '+%H:%M:%S') $(footprint -p $spid 2>/dev/null | grep 'phys_footprint:' | tr -s ' ')" >> $O/footprint.log; sleep 1; done ) &
samp=$!
echo "== $(date '+%H:%M:%S') warm"; curl -s -m 600 http://127.0.0.1:8017/v1/chat/completions -H "Content-Type: application/json" -d @$M/greedy-1.json > /dev/null
echo "== $(date '+%H:%M:%S') loaded"; sleep 15
for n in 1 2 3; do
  echo "== $(date '+%H:%M:%S') $n sessions"
  python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 1100000 --session big-1100000 --sessions $n --rounds 1 --max-tokens 400 --out $O/s$n.json 2> $O/s$n.err > /dev/null
  echo "== $(date '+%H:%M:%S') end $n"; sleep 20
done
kill $samp 2>/dev/null; kill $spid; $HOME/.local/bin/waitfor --gone $spid --timeout 2m > /dev/null 2>&1
echo MEM-DONE
