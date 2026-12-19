#!/bin/bash
# Trace which attention functions the server runs for a prefill chunk, a verify forward and a one-row step, for
# the 8-bit KV format and for native BF16 KV: one 19K-token request each, drafter on, as the full-context run.
set -u
S=$HOME/.cache/glimmer15/depth; M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219
E=$HOME/opt/omlx-glimmer
mkdir -p $S/serve $S/dispatch; ln -sfn $M/fit48-oq4e-g128 $S/serve/glimmer15
if lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null; then echo "port 8017 busy"; echo DISPATCH-DONE; exit 1; fi
for mode in affine8 native; do
  python3 $S/set_base.py $S/base $mode $M/drafter-g128-bf16
  DISPATCH_TRACE_OUT=$S/dispatch/dispatch-$mode.json PYTHONPATH=$E nohup $E/.venv/bin/python $W/tools/quant/serve_dispatch_trace.py serve --base-path $S/base --model-dir $S/serve --port 8017 --max-concurrent-requests 1 --memory-guard aggressive --no-cache > $S/dispatch/serve-$mode.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel-v2.jsonl --sizes 20000 --runs 1 --no-warmup --max-tokens 64 > $S/dispatch/bench-$mode.json 2> $S/dispatch/bench-$mode.err
  echo "== $mode: $(cut -c1-300 $S/dispatch/bench-$mode.json)"
  kill $pid; wait $pid 2>/dev/null
  for i in $(seq 1 30); do lsof -tiTCP:8017 -sTCP:LISTEN > /dev/null || break; sleep 1; done
done
echo DISPATCH-DONE
