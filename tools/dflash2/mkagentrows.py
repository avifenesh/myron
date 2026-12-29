"""One regen row per model call of the recorded agent sessions (agentgen.py), for myron dflash2 train.

toklog_patch.py logs each call's token ids, how it ended and its session. A log from before it recorded the last two
gives rows with finish and session null: the trainer counts them as finish_missing and tells the sessions apart by
their first user turn.
"""
import json, hashlib
n = 0
with open('/data/home/d2/regen/shard_agent.jsonl', 'w') as f:
    for l in open('/data/home/agent/out/toklog.jsonl'):
        x = json.loads(l)
        if not x['p'] or len(x['o']) < 8 or len(x['p']) + len(x['o']) > 65536:
            continue
        sha = hashlib.sha256(json.dumps(x['p'][-512:]).encode() + json.dumps(x['o'][:64]).encode()).hexdigest()
        f.write(json.dumps({"sha": sha, "domain": "agent", "thinking": True, "prompt_ids": x['p'], "response_ids": x['o'],
                            "finish": x.get('f'), "session": x.get('s')}) + "\n")
        n += 1
print('agent rows', n)
