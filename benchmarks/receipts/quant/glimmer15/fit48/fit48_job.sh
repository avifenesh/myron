#!/bin/bash
# The 48 GB candidate: calibrated 4-bit language weights at group 128 with Meta's quantized vision tower.
set -u
M=$HOME/models/glimmer15; W=$HOME/projects/myron.worktrees/glimmer15-mac-1219; O=$M/fit48; mkdir -p $O
Q=$HOME/models/omlx-serve-glimmer/Muse-Glimmer-1.5-30B-oQ4e; OUT=$M/fit48-oq4e-g128
cd $W; export PYTHONPATH=$W
[ -d $OUT ] || ~/.cache/glimmer15/venv/bin/python -m myron.quant.cli graft-glimmer-vision $Q $M/mlx-g128-bf16 $OUT > $O/graft.json 2> $O/graft.err || { echo GRAFT-FAILED; tail -3 $O/graft.err; }
head -c 500 $O/graft.json; echo; python3 $M/census2.py $OUT | head -6
python3 $M/set_glimmer.py dflash_enabled=true dflash_draft_model="\"$M/drafter-g128-bf16\"" dflash_draft_quant_enabled=false dflash_draft_quant_weight_bits=null dflash_draft_quant_group_size=null dflash_block_size=null dflash_verify_mode=null turboquant_kv_enabled=false > /dev/null
MODEL_DIR=$OUT nohup $M/serve_glimmer.sh --no-cache > $O/serve.log 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 90); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
spid=$(lsof -tiTCP:8017 -sTCP:LISTEN | head -1)
echo "== $(date '+%H:%M:%S') vision"
$HOME/opt/omlx-glimmer/.venv/bin/python $M/vision_test.py 8017 $O/vision 2>&1 | cut -c1-260
echo "== loaded: $(footprint -p $spid 2>/dev/null | grep phys_footprint | tr -s ' ' | tr '\n' ';')"
echo "== $(date '+%H:%M:%S') tasks"
python3 $W/tools/quant/bench_chat.py 8017 glimmer15 $M/gate/panel.jsonl --prompts $M/tasks.jsonl --runs 3 --max-tokens 384 > $O/tasks.json 2> $O/tasks.err
tail -c 90 $O/tasks.json; echo
python3 $M/mtp_stats.py $O/serve.log
kill $pid; wait $pid 2>/dev/null
echo FIT48-DONE
