#!/bin/bash
# For the shared-verify pull request: main alone and main plus the stack at its reviewed head, two 8-bit layouts.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/upstream4; mkdir -p $O
cd $E; test -z "$(git status --porcelain --untracked-files=no)" || { echo DIRTY; exit 1; }
git fetch -q $HOME/projects/omlx +perf/vlm-drafter-multirow-plain:refs/tmp/multiplain
setg() { python3 $M/set_glimmer.py "$@" > /dev/null; }
setg dflash_enabled=true turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8
for cfg in all skiplast; do for engine in ac72c2f8 refs/tmp/multiplain; do
  if [ $cfg = all ]; then setg turboquant_skip_last=false; else setg turboquant_skip_last=true; fi
  label=main; [ $engine = ac72c2f8 ] || label=stack
  (cd $E && git checkout -q --detach $engine)
  rm -rf $HOME/.cache/glimmer15/ssd-cache-up4; mkdir -p $HOME/.cache/glimmer15/ssd-cache-up4
  echo "== $(date '+%H:%M:%S') $cfg $label $(git -C $E rev-parse --short HEAD)"
  MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --paged-ssd-cache-dir $HOME/.cache/glimmer15/ssd-cache-up4 --paged-ssd-cache-max-size 10GB --hot-cache-max-size 0 --log-level info > $O/serve-$cfg-$label.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
  python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session up4-$cfg-$label --phase first --max-tokens 256 --out $O/first-$cfg-$label.json > /dev/null 2> $O/err
  sleep 10
  python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session up4-$cfg-$label --sessions 3 --rounds 5 --out $O/doc-$cfg-$label.json > /dev/null 2> $O/err
  python3 -c "
import json
e = sorted(x['decode_tok_s'] for q in json.load(open('$O/doc-$cfg-$label.json'))['rounds'][1:] for x in q['each'])
print('64K: each tok/s median', e[len(e)//2], 'worst', e[0], 'best', e[-1])"
  python3 $M/conc_bench.py 8017 glimmer15 $M/tasks.jsonl --names python,essay,sql --rounds 3 --out $O/short-$cfg-$label.json 2> $O/err | tail -1
  echo "$(footprint -p $spid 2>/dev/null | grep phys_footprint_peak | tr -s ' ') parked $(grep -c 'batch parked' $O/serve-$cfg-$label.log)"
  kill $pid; wait $pid 2>/dev/null
done; done
rm -rf $HOME/.cache/glimmer15/ssd-cache-up4; setg turboquant_skip_last=false
(cd $E && git checkout -q serve/glimmer15-v7); echo UPSTREAM4-DONE
