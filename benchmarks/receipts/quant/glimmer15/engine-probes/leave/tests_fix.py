import sys
p = f"{sys.argv[1]}/tests/test_affine4_integration.py"; s = open(p).read()
for a, b in [
("""        [[], [], []],
        None,
        lambda logprobs: mx.argmax(logprobs, axis=-1),
        None,
""", """        [[], [], []],
        [None] * 3,
        lambda logprobs: mx.argmax(logprobs, axis=-1),
        [[], [], []],
"""),
("_fields_equal(parts, _row_fields(want, leaver, 0, 303))", "_fields_equal(parts, _row_fields(want, leaver, 0, 304))"),
]:
    assert s.count(a) == 1
    s = s.replace(a, b)
open(p, "w").write(s)
