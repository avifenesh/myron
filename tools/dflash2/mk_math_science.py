import json, hashlib, random, zipfile, glob, io
import pyarrow.parquet as pq
rng = random.Random(20261220)
out = []
def add(text, dom):
    msgs = [{"role": "user", "content": text}]
    out.append({"messages": msgs, "domain": dom, "prompt_sha256": hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()})
t = pq.read_table('data/ms/numina/data/train-00000-of-00005.parquet', columns=['problem', 'source']).to_pylist()
rng.shuffle(t)
for r in t[:3000]:
    if 40 < len(r['problem']) < 4000: add(r['problem'], 'math')
s = pq.read_table('data/ms/sciq/data/train-00000-of-00001.parquet').to_pylist()
rng.shuffle(s)
for r in s[:1200]:
    opts = [r['correct_answer'], r['distractor1'], r['distractor2'], r['distractor3']]; rng.shuffle(opts)
    add(r['question'] + '\n\nOptions: ' + '; '.join(opts) + '\n\nExplain your reasoning.', 'science')
z = zipfile.ZipFile('data/ms/physics/physics.zip')
names = [n for n in z.namelist() if n.endswith('.json')]
rng.shuffle(names)
for n in names[:1200]:
    j = json.loads(z.read(n))
    q = j.get('message_1') or ''
    if len(q) > 40: add(q, 'science')
with open('data/ms/ms.jsonl', 'w') as f:
    for r in out: f.write(json.dumps(r) + '\n')
import collections; print(len(out), collections.Counter(r['domain'] for r in out))
