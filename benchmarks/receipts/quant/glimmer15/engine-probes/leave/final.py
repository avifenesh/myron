import sys
p = f"{sys.argv[1]}/omlx/turboquant_kv.py"; s = open(p).read()
a = """            # Cut before the gather: a cut gather is a view, and MLX copies a view on write.
            # Keep the spare columns past the written end.
"""
b = """            # Cut first: MLX copies a cut gather again on the next write.
            # Keep the spare columns past the written end.
"""
assert s.count(a) == 1
open(p, "w").write(s.replace(a, b))
