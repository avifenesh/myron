#!/bin/bash
# Numbers for the upstream pull requests on the fixed heads, each against main alone:
#   the batched speculation stack over KV layouts (8-bit on all global layers, 8-bit with the default skip-last,
#   plain KV), three sessions at short context and on a 64K-token document; and the short-cache change, one session.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/upstream2; mkdir -p $O
cd $E
test -z "$(git status --porcelain --untracked-files=no)" || { echo DIRTY; exit 1; }
git branch -f tmp/main-short2 ac72c2f8 && git checkout -q tmp/main-short2
for c in $(git rev-list --reverse ac72c2f8..refs/tmp/short); do git cherry-pick $c > /dev/null 2>&1 || { echo "short cherry-pick failed at $c"; exit 2; }; done
git branch -f tmp/main-multi2 ac72c2f8 && git checkout -q tmp/main-multi2
for c in $(git rev-list --reverse ac72c2f8..refs/tmp/multi); do git cherry-pick $c > /dev/null 2>&1 || { echo "multi cherry-pick failed at $c"; exit 2; }; done
setg() { python3 $M/set_glimmer.py "$@" > /dev/null; }
serve() { name=$1; maxc=$2; shift 2
  MAXC=$maxc MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh "$@" > $O/serve-$name.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1); }
stop() { kill $pid; wait $pid 2>/dev/null; }
fp() { footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s " " | tr "\n" ";"; }
setg dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false
for cfg in affine8-all affine8-skiplast plain; do
  case $cfg in
    affine8-all) setg turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=false;;
    affine8-skiplast) setg turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=true;;
    plain) setg turboquant_kv_enabled=false turboquant_skip_last=true;;
  esac
  SSD=$HOME/.cache/glimmer15/ssd-cache-up2
  rm -rf $HOME/.cache/glimmer15/ssd-cache-up2; mkdir -p $SSD
  for engine in ac72c2f8 tmp/main-multi2; do
    label=$(basename $engine); [ $label = ac72c2f8 ] && label=main
    (cd $E && git checkout -q $engine && echo "== $(date '+%H:%M:%S') $cfg on $label $(git rev-parse --short HEAD)")
    serve $cfg-$label 3 --paged-ssd-cache-dir $SSD --paged-ssd-cache-max-size 20GB --hot-cache-max-size 0
    if [ $label = main ]; then
      python3 $W/tools/quant/cache_probe.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session up2-$cfg --phase first --max-tokens 256 --out $O/first-$cfg.json 2> $O/first-$cfg.err | tail -1 | cut -c1-200
      sleep 15
    fi
    python3 $M/conc_depth.py 8017 glimmer15 $M/gate/panel-v2.jsonl --size 70000 --session up2-$cfg --sessions 3 --rounds 3 --out $O/doc-$cfg-$label.json 2> $O/doc-$cfg-$label.err > /dev/null
    python3 -c "
import json
r = json.load(open('$O/doc-$cfg-$label.json'))['rounds'][1:]
each = sorted(x['decode_tok_s'] for row in r for x in row['each'])
print('64K doc, three sessions: each tok/s median', each[len(each)//2], 'best', each[-1], 'cached', [x['cached_tokens'] for x in r[-1]['each']])"
    python3 $M/conc_bench.py 8017 glimmer15 $M/tasks.jsonl --names python,essay,sql --rounds 3 --out $O/short-$cfg-$label.json 2> $O/short-$cfg-$label.err | tail -1
    python3 $M/mtp_stats.py $O/serve-$cfg-$label.log; echo "footprint: $(fp)"
    stop
  done
done
rm -rf $HOME/.cache/glimmer15/ssd-cache-up2
setg turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 turboquant_skip_last=false
(cd $E && git checkout -q tmp/main-short2 && echo "== $(date '+%H:%M:%S') one session, main + short cache $(git rev-parse --short HEAD)")
serve one-short 1 --no-cache
python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel.jsonl --prompts $M/tasks.jsonl --runs 3 --max-tokens 384 > $O/tasks-main-short.json 2> $O/tasks-main-short.err
tail -c 90 $O/tasks-main-short.json; echo; python3 $M/mtp_stats.py $O/serve-one-short.log; stop
(cd $E && git checkout -q serve/glimmer15-v2 && echo "engine back on $(git branch --show-current)")
echo UPSTREAM2-DONE
