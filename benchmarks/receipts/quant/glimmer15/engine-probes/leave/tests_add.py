import sys
root = sys.argv[1]
p = f"{root}/tests/test_affine4_integration.py"; s = open(p).read()
anchor = '''@pytest.mark.parametrize(
    "scheme,bits,cache_class",
    [
        ("affine4", 4, Affine4KVCache),
        ("affine8", 8, Affine8KVCache),
    ],
)
def test_specprefill_cache_lifecycle_stays_affine(
'''
assert s.count(anchor) == 1
new = '''def _attend_packed(inputs, cache):
    table = mx.random.normal((32, 2, 1, 64), key=mx.random.key(7))
    hidden = table[inputs[:, 0]]
    for layer in cache:
        mask = layer.make_mask(1)
        keys, values = layer.update_and_fetch(hidden, hidden)
        hidden = layer.attention(hidden, keys, values, scale=1.0, mask=mask)
    return hidden.reshape(hidden.shape[0], 1, -1) @ table.reshape(32, -1).T


def _append_zeros(inputs, cache):
    token = mx.zeros((inputs.shape[0], 2, 1, 64), mx.float16)
    for layer in cache:
        layer.update_and_fetch(token, token)
    states = [part for layer in cache for state in layer.state for part in state]
    return mx.depends(mx.zeros((inputs.shape[0], 1, 32)), states)


def _three_row_batch(model, length, leaver, steps):
    # The leaving row is the longest, so the rows that stay share left padding.
    lengths = [length if row == leaver else length - 16 - 8 * row for row in range(3)]
    layers = [
        BatchAffine8KVCache.merge(
            [_affine8_cache(n, 10 * i + row) for row, n in enumerate(lengths)]
        )
        for i in range(4)
    ]
    return GenerationBatch(
        model,
        [0, 1, 2],
        mx.array([1, 2, 3]),
        layers,
        [[], [], []],
        None,
        lambda logprobs: mx.argmax(logprobs, axis=-1),
        None,
        [StopSequences()] * 3,
        [steps if row == leaver else 100 for row in range(3)],
    )


@pytest.mark.parametrize("leaver", [0, 1, 2])
def test_a_row_leaves_a_packed_batch_one_layer_at_a_time(monkeypatch, leaver):
    monkeypatch.setattr("omlx.scheduler._EARLY_GROWTH_MIN_BYTES", 0)
    batch = _three_row_batch(_append_zeros, 4096, leaver, steps=2)
    batch.next()
    mx.synchronize()
    mx.clear_cache()
    bank = sum(a.nbytes for s in batch.prompt_cache[0].state for a in s)

    def step():
        mx.synchronize()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        responses = batch.next()
        mx.synchronize()
        return responses, mx.get_peak_memory() - before

    clears = []
    clear_cache = mx.clear_cache
    monkeypatch.setattr(mx, "clear_cache", lambda: clears.append(clear_cache()))
    responses, leave_peak = step()
    assert [r.uid for r in responses if r.prompt_cache] == [leaver]
    assert leave_peak < 1.25 * bank
    assert len(clears) == len(batch.prompt_cache)
    _, append_peak = step()
    assert append_peak < 0.25 * bank


@pytest.mark.parametrize("leaver", [0, 1, 2])
def test_a_row_leaving_a_packed_batch_changes_no_row(scheduler, leaver):
    def decode(steps):
        batch = _three_row_batch(_attend_packed, 300, leaver, steps)
        responses = [r for _ in range(12) for r in batch.next()]
        tokens = {
            uid: [r.token for r in responses if r.uid == uid] for uid in range(3)
        }
        finished = [r.prompt_cache for r in responses if r.prompt_cache]
        return batch, tokens, finished

    with mx.stream(mx.cpu):
        whole, expected, _ = decode(100)
        batch, tokens, (finished,) = decode(3)
        assert len(set(expected[leaver])) > 3
        expected[leaver] = expected[leaver][:3]
        assert tokens == expected

        stored, _ = scheduler._extract_cache_states(finished)
        for i, layer in enumerate(batch.prompt_cache):
            want = whole.prompt_cache[i]
            parts = [part for state in stored[i]["state"] for part in state]
            assert _fields_equal(parts, _row_fields(want, leaver, 0, 303))
            for row, uid in enumerate(batch.uids):
                length = layer.offset[row].item()
                start, end = layer.left_padding[row].item(), layer._phys_end
                assert end - start == length == want.offset[uid].item()
                assert _fields_equal(
                    _row_fields(layer, row, start, end),
                    _row_fields(want, uid, want._phys_end - length, want._phys_end),
                )


def test_a_snapshot_taken_between_steps_is_left_alone_when_a_row_leaves():
    batch = _three_row_batch(_append_zeros, 300, 0, steps=2)
    batch.next()
    generator = BatchGenerator(_append_zeros)
    generator._generation_batch = batch
    snapshot, _ = generator.extract_cache([1])[1]
    keys = snapshot[0].keys
    batch.next()
    assert batch.uids == [2, 1]
    assert snapshot[0].keys is keys
    generator.close()


'''
s = s.replace(anchor, new + anchor)
a = "from mlx_lm.models.cache import (\n    ArraysCache,"
assert s.count(a) == 1
s = s.replace(a, "from mlx_lm.generate import BatchGenerator, GenerationBatch, StopSequences\n" + a)
open(p, "w").write(s)
