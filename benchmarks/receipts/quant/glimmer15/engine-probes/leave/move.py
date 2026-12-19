import sys
p = f"{sys.argv[1]}/tests/test_affine4_integration.py"; s = open(p).read()
i = s.index("def _attend_packed("); j = s.index('@pytest.mark.parametrize(\n    "scheme,bits,cache_class",')
block = s[i:j]
s = s[:i] + s[j:]
open(p, "w").write(s.rstrip("\n") + "\n\n\n" + block.rstrip("\n") + "\n")
