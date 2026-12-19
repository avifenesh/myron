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

sub("omlx/scheduler.py", [
("def _patched_extend_cache(cache_a, cache_b):\n", HELPER + "def _patched_extend_cache(cache_a, cache_b):\n"),
("""            # Metal returns the old bank to the pool after the eval has returned.
            mx.synchronize()
            BlockAwarePrefixCache._flush_restore_pool_if_over(_EARLY_GROWTH_MIN_BYTES)
""", "            _clear_replaced_bank(layer)\n"),
])
sub(T, [
("def _three_row_batch(model, length, leaver, steps):\n    # The leaving row is", "def _three_row_batch(model, length, leavers, steps):\n    # The first leaving row is"),
("""    lengths = [length if row == leaver else length - 16 - 8 * row for row in range(3)]
""", """    lengths = [
        length if row == leavers[0] else length - 16 - 8 * row for row in range(3)
    ]
"""),
("[steps if row == leaver else 100 for row in range(3)]", "[steps if row in leavers else 100 for row in range(3)]"),
("""@pytest.mark.parametrize("leaver", [0, 1, 2])
def test_a_row_leaves_a_packed_batch_one_layer_at_a_time(monkeypatch, leaver):
    monkeypatch.setattr("omlx.scheduler._EARLY_GROWTH_MIN_BYTES", 1)
    batch = _three_row_batch(_append_zeros, 4096, leaver, steps=2)
""", """@pytest.mark.parametrize("leavers", [(0,), (1,), (2,), (0, 2)])
def test_a_leave_peaks_at_one_packed_layer(monkeypatch, leavers):
    monkeypatch.setattr("omlx.scheduler._EARLY_GROWTH_MIN_BYTES", 1)
    batch = _three_row_batch(_append_zeros, 4096, leavers, steps=2)
"""),
("""    clears = []
    clear_cache = mx.clear_cache
    monkeypatch.setattr(mx, "clear_cache", lambda: clears.append(clear_cache()))
    responses, leave_peak = step()
    assert [r.uid for r in responses if r.prompt_cache] == [leaver]
    assert leave_peak < 1.25 * bank
    assert len(clears) == len(batch.prompt_cache)
    _, append_peak = step()
    assert append_peak < 0.25 * bank
""", """    responses, leave_peak = step()
    assert tuple(r.uid for r in responses if r.prompt_cache) == leavers
    assert leave_peak < 1.25 * bank
    _, append_peak = step()
    assert append_peak < 0.25 * bank


@pytest.mark.parametrize("large", [True, False])
@pytest.mark.parametrize("leavers", [(0, 2), (0, 1, 2)])
def test_a_leave_releases_each_packed_layer_before_the_next(
    monkeypatch, leavers, large
):
    batch = _three_row_batch(_append_zeros, 300, leavers, steps=2)
    batch.next()
    layers = list(batch.prompt_cache)
    if large:
        monkeypatch.setattr("omlx.scheduler._EARLY_GROWTH_MIN_BYTES", 1)
    events = []

    def spy(owner, name, event):
        original = getattr(owner, name)

        def call(*args):
            events.append(event(*args))
            return original(*args)

        monkeypatch.setattr(owner, name, call)

    spy(BatchAffine8KVCache, "filter", lambda c, keep: ("gather", layers.index(c)))
    spy(scheduler_module, "_detach_finished_row", lambda row: ("copy out", len(row)))
    spy(mx, "synchronize", lambda *args: "synchronize")
    monkeypatch.setattr(
        BlockAwarePrefixCache,
        "_flush_restore_pool_if_over",
        lambda limit: events.append(("flush over", limit)),
    )
    batch.next()

    expected = []
    for i, layer in enumerate(layers if len(leavers) < 3 else []):
        expected += [("gather", i), ("copy out", 2), ("flush over", 4 * 1024**3)]
        if large:
            expected += ["synchronize", ("flush over", layer.nbytes)]
    # The step itself appends one token after the sizes were read.
    assert events == expected
"""),
("_three_row_batch(_attend_packed, 300, leaver, steps)", "_three_row_batch(_attend_packed, 300, [leaver], steps)"),
("_three_row_batch(_append_zeros, 300, 0, steps=2)", "_three_row_batch(_append_zeros, 300, [0], steps=2)"),
("from omlx.affine4 import (\n", "import omlx.scheduler as scheduler_module\nfrom omlx.affine4 import (\n"),
("    # The step itself appends one token after the sizes were read.\n", ""),
])
