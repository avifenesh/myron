#!/bin/bash
# Full context on the real server with the SSD cache on: one cold read of about 1M tokens, the turns after it,
# a restart, decode at depth before and after the rows kernel, then three sessions on the document at once.
set -u
SIZE=${SIZE:-1100000}
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/big; mkdir -p $O
SSD=$HOME/.cache/glimmer15/ssd-cache
CACHE="--paged-ssd-cache-dir $SSD --paged-ssd-cache-max-size 70GB --hot-cache-max-size 0"
setg() { python3 $M/set_glimmer.py "$@" > /dev/null; }
serve() { name=$1
  MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh $CACHE > $O/serve-$name.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
  ( while kill -0 $pid 2>/dev/null; do echo "$(date '+%H:%M:%S') $name $(footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s ' ' | tr '\n' ';')" >> $O/footprint.log; sleep 30; done ) &
  samp=$!; }
stop() { kill $samp 2>/dev/null; kill $pid; wait $pid 2>/dev/null; }
fp() { footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s " " | tr "\n" ";"; }
(cd $E && git checkout -q serve/glimmer15-multi && echo "engine $(git rev-parse --short HEAD) $(git branch --show-current)")
setg turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false
rm -rf $HOME/.cache/glimmer15/ssd-cache; mkdir -p $SSD
echo "== $(date '+%H:%M:%S') cold read"
serve cold
python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session big-$SIZE --phase first --max-tokens 256 --timeout 43200 --out $O/first-$SIZE.json 2> $O/first.err
echo "first done: $(fp); ssd $(du -sh $SSD | cut -f1)"
stop
echo "== $(date '+%H:%M:%S') restart, decode at depth (rows kernel)"
serve after
python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session big-$SIZE --phase restart --max-tokens 256 --timeout 43200 --out $O/restart-$SIZE.json 2> $O/restart.err
python3 $M/depth_decode.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session big-$SIZE --runs 5 --out $O/decode-after-$SIZE.json 2> $O/decode-after.err | tail -1
python3 $M/mtp_stats.py $O/serve-after.log; echo "one session: $(fp)"
echo "== $(date '+%H:%M:%S') three sessions on the document"
python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session big-$SIZE --sessions 3 --rounds 2 --out $O/three-$SIZE.json 2> $O/three.err
echo "three sessions: $(fp)"
stop
echo "== $(date '+%H:%M:%S') decode at depth before the rows kernel"
(cd $E && git checkout -q perf/verify-route-vs-stock && echo "engine $(git rev-parse --short HEAD) $(git branch --show-current)")
serve before
python3 $M/depth_decode.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size $SIZE --session big-$SIZE --runs 5 --out $O/decode-before-$SIZE.json 2> $O/decode-before.err | tail -1
python3 $M/mtp_stats.py $O/serve-before.log
stop
(cd $E && git checkout -q serve/glimmer15-multi && echo "engine back on $(git branch --show-current)")
tail -2 $O/first.err $O/restart.err $O/decode-after.err $O/three.err $O/decode-before.err | cut -c1-300
echo BIG-DONE
