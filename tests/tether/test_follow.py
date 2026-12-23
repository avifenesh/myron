"""The teacher's follower turns arriving target-generated rows into the same batches after a restart."""

import json
import time
import types

from myron.tether.teacher_worker import Follower


def _rows(n, seed):
    import random

    rng = random.Random(seed)
    out = []
    for i in range(n):
        p = [rng.randrange(10, 900) for _ in range(rng.randrange(40, 200))]
        r = [rng.randrange(10, 900) for _ in range(rng.randrange(30, 300))]
        out.append({"sha": f"s{seed}-{i}", "turn": 0, "domain": "chat", "prompt_ids": p, "response_ids": r})
    return out


def test_follower_batches_are_deterministic(tmp_path):
    d = tmp_path / "harvest" / "gen1"
    d.mkdir(parents=True)
    for c in range(3):
        (d / f"chunk-{c:06d}.jsonl").write_text("\n".join(json.dumps(r) for r in _rows(100, c)) + "\n")
    args = types.SimpleNamespace(max_seq_len=16384, follow_chunk=64, batch_size=8, max_batch_tokens=4096)

    def collect():
        f = Follower(str(tmp_path / "harvest/*/chunk-*.jsonl"), args, set())
        for _ in range(100):
            if f.rows >= 256:
                break
            time.sleep(0.05)
        f.stop = True
        out = []
        while (b := f.take()) is not None:
            out.append([tuple(x[0][:5]) for x in b])
        return f.rows, out

    rows1, b1 = collect()
    _, b2 = collect()
    assert rows1 == 256 and b1 == b2 and len(b1) > 0  # 300 rows -> 4 full chunks of 64; 44 wait for more
