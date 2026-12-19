import sys
p = f"{sys.argv[1]}/tests/test_affine4_integration.py"; s = open(p).read()
for a, b in [
("""        tokens = {
            uid: [r.token for r in responses if r.uid == uid] for uid in range(3)
        }
        finished = [r.prompt_cache for r in responses if r.prompt_cache]
        return batch, tokens, finished
""", """        rows = [[r for r in responses if r.uid == uid] for uid in range(3)]
        return batch, rows
"""),
("""        whole, expected, _ = decode(100)
        batch, tokens, (finished,) = decode(3)
        assert len(set(expected[leaver])) > 3
        expected[leaver] = expected[leaver][:3]
        assert tokens == expected

        stored, _ = scheduler._extract_cache_states(finished)
""", """        whole, expected = decode(100)
        batch, rows = decode(3)
        expected[leaver] = expected[leaver][:3]
        for got, want in zip(rows, expected):
            assert [r.token for r in got] == [r.token for r in want]
            for a, b in zip(got, want):
                assert mx.allclose(a.logprobs, b.logprobs, atol=1e-4).item()

        stored, _ = scheduler._extract_cache_states(rows[leaver][-1].prompt_cache)
"""),
]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s)
