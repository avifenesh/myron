#!/bin/bash
# Three sessions at once on the 48 GB build: plain batched decode (today) against batched speculation.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; E=$HOME/opt/omlx-glimmer; O=$M/multi; mkdir -p $O
R=$HOME/.cache/glimmer15/batched
setg() { python3 $M/set_glimmer.py "$@" > /dev/null; }
serve() { name=$1
  MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --no-cache > $O/serve-$name.log 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
  spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1); }
stop() { kill $pid; wait $pid 2>/dev/null; }
fp() { footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s " " | tr "\n" ";"; }
python3 -c "
import json
rows = {r['name']: r['prompt'] for r in map(json.loads, open('$M/tasks.jsonl'))}
for i, n in enumerate(('python', 'essay', 'go'), 1):
    open('$O/p%d.txt' % i, 'w').write(rows[n])
"
setg turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false
for engine in serve/glimmer15 serve/glimmer15-multi; do
  label=$(basename $engine)
  (cd $E && git checkout -q $engine && echo "== $(date '+%H:%M:%S') engine $(git rev-parse --short HEAD) $engine")
  serve $label
  python3 $M/conc_bench.py 8017 glimmer15 $M/tasks.jsonl --names python,essay,sql --rounds 3 --out $O/three-$label.json 2> $O/three-$label.err | tail -1
  python3 $M/conc_bench.py 8017 glimmer15 $M/tasks.jsonl --names python,essay --rounds 2 --out $O/two-$label.json 2> $O/two-$label.err | tail -1
  echo "footprint: $(fp)"
  grep -c "shared verify" $O/serve-$label.log
  python3 $M/mtp_stats.py $O/serve-$label.log
  stop
done
echo "== $(date '+%H:%M:%S') one session on the multi engine (short-cache change)"
serve single-multi
python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel.jsonl --prompts $M/tasks.jsonl --runs 3 --max-tokens 384 > $O/tasks-multi.json 2> $O/tasks-multi.err
tail -c 90 $O/tasks-multi.json; echo; python3 $M/mtp_stats.py $O/serve-single-multi.log
echo "== $(date '+%H:%M:%S') greedy: each alone with the drafter, then together"
python3 $R/real_checks.py run --model glimmer15 --tag solo-spec --max-tokens 400 --prompts $O/p1.txt $O/p2.txt $O/p3.txt > $O/real-solo-spec.log 2>&1
python3 $R/real_checks.py run --model glimmer15 --tag concurrent --concurrent --max-tokens 400 --prompts $O/p1.txt $O/p2.txt $O/p3.txt > $O/real-concurrent.log 2>&1
stop
setg dflash_enabled=false
serve plain-multi
python3 $R/real_checks.py run --model glimmer15 --tag solo-plain --max-tokens 400 --prompts $O/p1.txt $O/p2.txt $O/p3.txt > $O/real-solo-plain.log 2>&1
python3 $R/real_checks.py run --model glimmer15 --tag concurrent-plain --concurrent --max-tokens 400 --prompts $O/p1.txt $O/p2.txt $O/p3.txt > $O/real-concurrent-plain.log 2>&1
stop
setg dflash_enabled=true
python3 $R/real_checks.py compare solo-plain solo-spec concurrent concurrent-plain 2>&1 | cut -c1-300
(cd $E && git checkout -q serve/glimmer15-multi)
echo MULTI-DONE
