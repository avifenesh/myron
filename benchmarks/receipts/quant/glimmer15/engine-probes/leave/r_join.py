import sys, re
root = sys.argv[1]
def sub(path, pairs):
    p = f"{root}/{path}"; s = open(p).read()
    for a, b in pairs:
        assert s.count(a) == 1, (path, s.count(a), a[:80])
        s = s.replace(a, b)
    open(p, "w").write(s)
HELPER = '''def _clear_replaced_bank(layer: Any) -> None:
    """Clear the pool once a large layer's rows changed: no later layer fits its old buffers."""
    try:
        state = layer.state
    except (AttributeError, NotImplementedError):
        return
    size = sum(a.nbytes for _, a in tree_flatten(state) if isinstance(a, mx.array))
    if size < _EARLY_GROWTH_MIN_BYTES:
        return
    # Metal returns the old buffers to the pool after the eval has returned.
    mx.synchronize()
    BlockAwarePrefixCache._flush_restore_pool_if_over(size)


'''
T = "tests/test_affine4_integration.py"

p = f"{root}/omlx/scheduler.py"; s = open(p).read()
a = s.index("def _eval_cache_layer("); b = s.index("def _patched_extend_cache(")
s = s[:a] + '''def _eval_cache_layer(layer: Any) -> None:
    """Materialize a merged or joined layer and flush the pool of its donors."""
    try:
        state = layer.state
    except (AttributeError, NotImplementedError):
        state = None
    if state is not None:
        mx.eval(state)
    BlockAwarePrefixCache._flush_restore_pool_if_over(_RESTORE_POOL_FLUSH_BYTES)


''' + HELPER + s[b:]
assert s.count("_eval_cache_layer(layer, wider=True)") == 2
s = s.replace("_eval_cache_layer(layer, wider=True)", "_eval_cache_layer(layer)\n        _clear_replaced_bank(layer)")
open(p, "w").write(s)
p = f"{root}/{T}"; s = open(p).read()
a = s.index("def test_join_of_large_banks_clears_the_pool_after_each_layer"); b = s.index("@pytest.mark.parametrize(", a)
s = s[:a] + '''@pytest.mark.parametrize("large", [True, False])
@pytest.mark.parametrize("path", ["join", "merge"])
def test_each_large_joined_layer_flushes_its_donors(monkeypatch, path, large):
    generate = importlib.import_module("mlx_lm.generate")
    if large:
        monkeypatch.setattr("omlx.scheduler._EARLY_GROWTH_MIN_BYTES", 1)
    running = [_affine8_cache(600, 10 + i) for i in range(4)]
    joining = [_affine8_cache(600, 20 + i) for i in range(4)]
    expected = [
        [[mx.contiguous(part) for part in _row_fields(c, 0, 0, 600)] for c in rows]
        for rows in (running, joining)
    ]
    mx.eval(expected)
    events = []

    def donors_left():
        return sum(c is not None for c in running), sum(c is not None for c in joining)

    synchronize = mx.synchronize
    monkeypatch.setattr(
        mx, "synchronize", lambda *a: (events.append("synchronize"), synchronize(*a))
    )
    monkeypatch.setattr(
        BlockAwarePrefixCache,
        "_flush_restore_pool_if_over",
        lambda limit: events.append((limit, donors_left())),
    )
    if path == "join":
        batch = generate._extend_cache(running, joining)
    else:
        batch = generate._merge_caches([running, joining])

    wanted = []
    for i, layer in enumerate(batch):
        left = (3 - i, 3 - i)
        wanted.append((4 * 1024**3, left))
        if large:
            wanted += ["synchronize", (layer.nbytes, left)]
        assert _fields_equal(_row_fields(layer, 0, 0, 600), expected[0][i])
        assert _fields_equal(_row_fields(layer, 1, 0, 600), expected[1][i])
    assert events == wanted


''' + s[b:]
open(p, "w").write(s)
