import sys
p = f"{sys.argv[1]}/tests/test_affine4_integration.py"; s = open(p).read()
for a, b in [
("""    table = mx.random.normal((32, 2, 1, 64), key=mx.random.key(7))
    hidden = table[inputs[:, 0]]
""", """    embed = mx.random.normal((32, 2, 1, 64), key=mx.random.key(7))
    head = mx.random.normal((128, 32), key=mx.random.key(8))
    hidden = embed[inputs[:, 0]]
"""),
("keys, values, scale=1.0, mask=mask)\n    return hidden.reshape(hidden.shape[0], 1, -1) @ table.reshape(32, -1).T", "keys, values, scale=0.125, mask=mask)\n    return hidden.reshape(hidden.shape[0], 1, -1) @ head"),
('monkeypatch.setattr("omlx.scheduler._EARLY_GROWTH_MIN_BYTES", 0)\n    batch = _three', 'monkeypatch.setattr("omlx.scheduler._EARLY_GROWTH_MIN_BYTES", 1)\n    batch = _three'),
]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s)
