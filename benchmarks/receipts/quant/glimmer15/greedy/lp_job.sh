#!/bin/bash
# Top-2 log-probabilities of the plain greedy run at the token where the drafter run departs.
set -u
M=$HOME/models/glimmer15; E=$HOME/opt/omlx-glimmer; O=$M/bisect
python3 $M/set_glimmer.py dflash_enabled=false turboquant_kv_enabled=true turboquant_kv_scheme='"affine8"' turboquant_kv_bits=8 > /dev/null
(cd $E && git checkout -q serve/glimmer15)
MODEL_DIR=$M/fit48-oq4e-g128 nohup $M/serve_glimmer.sh --no-cache > $O/serve-logprobs.log 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8017/v1/models > /dev/null && break; sleep 2; done
for i in 2 3; do
  python3 -c "
import json
d = json.load(open('$M/greedy-$i.json')); d['logprobs'] = True; d['top_logprobs'] = 3
json.dump(d, open('$O/req-lp-$i.json', 'w'))"
  curl -s -m 900 http://127.0.0.1:8017/v1/chat/completions -H "Content-Type: application/json" -d @$O/req-lp-$i.json > $O/lp-$i.json
done
kill $pid; wait $pid 2>/dev/null
python3 $M/set_glimmer.py dflash_enabled=true > /dev/null
python3 $M/lp_look.py $O
echo LP-DONE
