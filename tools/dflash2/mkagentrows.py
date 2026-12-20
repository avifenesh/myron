import json, hashlib
n = 0
with open('/data/home/d2/regen/shard_agent.jsonl', 'w') as f:
    for l in open('/data/home/agent/out/toklog.jsonl'):
        x = json.loads(l)
        if not x['p'] or len(x['o']) < 8 or len(x['p']) + len(x['o']) > 65536:
            continue
        sha = hashlib.sha256(json.dumps(x['p'][-512:]).encode() + json.dumps(x['o'][:64]).encode()).hexdigest()
        f.write(json.dumps({"sha": sha, "domain": "agent", "thinking": True, "prompt_ids": x['p'], "response_ids": x['o'], "finish": "stop"}) + "\n")
        n += 1
print('agent rows', n)
