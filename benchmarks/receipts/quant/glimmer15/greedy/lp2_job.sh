#!/bin/bash
# Top-3 log-probabilities of the solo plain greedy run at the token where each other run departs.
set -u
M=$HOME/models/glimmer15; O=$M/multi; R=$HOME/.cache/glimmer15/batched/real
ls $R | head -20
python3 $M/set_glimmer.py dflash_enabled=false > /dev/null
MAXC=3 MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --no-cache > $O/serve-lp.log 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
for i in 1 2 3; do
  python3 -c "
import json
body = {'model': 'glimmer15', 'messages': [{'role': 'user', 'content': open('$O/p$i.txt').read()}], 'max_tokens': 400, 'temperature': 0, 'stream': False, 'logprobs': True, 'top_logprobs': 3}
json.dump(body, open('$O/req-lp-$i.json', 'w'))"
  curl -s -m 900 http://127.0.0.1:8017/v1/chat/completions -H "Content-Type: application/json" -d @$O/req-lp-$i.json > $O/lp-$i.json
done
kill $pid; wait $pid 2>/dev/null
python3 $M/set_glimmer.py dflash_enabled=true > /dev/null
python3 $M/lp_look2.py $O $R
echo LP2-DONE
