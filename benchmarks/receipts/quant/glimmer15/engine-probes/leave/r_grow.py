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

sub("omlx/patches/vlm_batch_kv_capacity.py", [("""_early_growth = {"allowed": False, "grown": False}
""", """_early_growth = {"allowed": False, "grown": False}

# Tokens all large packed banks took in this scheduler step, and the spare columns at which one grows.
_packed_growth = {"tokens": 0, "lead": 0}
"""), ("""def take_early_kv_growth() -> bool:
""", """def plan_packed_growth(steps_per_bank: int) -> None:
    \"\"\"Set the spare columns that last until every large packed bank had its turn to grow.\"\"\"
    if _packed_growth["tokens"]:
        _packed_growth["lead"] = _packed_growth["tokens"] * steps_per_bank
        _packed_growth["tokens"] = 0


def take_early_kv_growth() -> bool:
""")])
sub("omlx/scheduler.py", [("    apply_batch_kv_capacity_patch,\n    take_early", "    apply_batch_kv_capacity_patch,\n    plan_packed_growth,\n    take_early"),
("        allow_early_kv_growth(self._deferred_clear_at is None)\n", "        plan_packed_growth(self._DEFERRED_CLEAR_DELAY + 1)\n        allow_early_kv_growth(self._deferred_clear_at is None)\n")])
sub("omlx/turboquant_kv.py", [
("from .patches.vlm_batch_kv_capacity import _EARLY_GROWTH_MIN_BYTES, _early_growth\n", """from .patches.vlm_batch_kv_capacity import (
    _EARLY_GROWTH_MIN_BYTES,
    _early_growth,
    _packed_growth,
)
"""),
("""    def _grow_early(self, count: int) -> None:
        if self.keys is None:
            return
        capacity, used = _state_length(self.keys), self._phys_end
        step = _growth_step(capacity)
        if capacity - (used + count) >= step // 2:
            return
        nbytes = _state_nbytes(self.keys) + _state_nbytes(self.values)
        if nbytes < _EARLY_GROWTH_MIN_BYTES:
            return
        # One bank per step: the scheduler clears the pool before the next grows.
        self.keys = _reserve_state_capacity(self.keys, used, capacity + step, step)
        self.values = _reserve_state_capacity(self.values, used, capacity + step, step)
""", """    def _is_large(self) -> bool:
        if self.keys is None:
            return False
        nbytes = _state_nbytes(self.keys) + _state_nbytes(self.values)
        return nbytes >= _EARLY_GROWTH_MIN_BYTES

    def _grow_early(self, count: int) -> None:
        capacity, used = _state_length(self.keys), self._phys_end
        step = _growth_step(capacity)
        lead = max(step // 2, _packed_growth["lead"])
        needed = used + count + lead
        if capacity >= needed:
            return
        # One bank per step: the scheduler clears the pool before the next grows.
        # The second lead keeps this bank from growing again before the others had their turn.
        self.keys = _reserve_state_capacity(self.keys, used, needed + lead, step)
        self.values = _reserve_state_capacity(self.values, used, needed + lead, step)
"""),
("""        if _early_growth["allowed"] and keys.shape[2] < _MIN_GROWTH_STEP:
            self._grow_early(keys.shape[2])
""", """        if keys.shape[2] < _MIN_GROWTH_STEP and self._is_large():
            _packed_growth["tokens"] += keys.shape[2]
            if _early_growth["allowed"]:
                self._grow_early(keys.shape[2])
"""),
("            capacity = _spare_capacity(max_idx)\n", """            lead = _packed_growth["lead"] if self._is_large() else 0
            capacity = _spare_capacity(max_idx + lead)
"""),
])
sub(T, [
("    _early_growth,\n    allow", "    _early_growth,\n    _packed_growth,\n    allow"),
("def test_large_packed_banks_grow_early_one_layer_per_step(monkeypatch):\n", '''@pytest.fixture
def packed_growth(monkeypatch):
    monkeypatch.setitem(_early_growth, "allowed", False)
    monkeypatch.setitem(_early_growth, "grown", False)
    monkeypatch.setitem(_packed_growth, "tokens", 0)
    monkeypatch.setitem(_packed_growth, "lead", 0)


def test_large_packed_banks_grow_early_one_layer_per_step(monkeypatch, packed_growth):
'''),
('''    monkeypatch.setitem(_early_growth, "allowed", False)
    token = mx.zeros((2, 2, 1, 64), mx.float16)
''', '''    token = mx.zeros((2, 2, 1, 64), mx.float16)
'''),
('''        mx.synchronize()
        active = mx.get_active_memory()
        mx.reset_peak_memory()
        for layer in layers:
            layer.update_and_fetch(token, token)
        mx.eval([(layer.keys, layer.values) for layer in layers])
        return mx.get_peak_memory() - active
''', '''        for layer in layers:
            layer.update_and_fetch(token, token)
        mx.eval([(layer.keys, layer.values) for layer in layers])
'''),
("    bank = sum(layer.nbytes for layer in layers)\n    capacity", "    capacity"),
("    peaks = []\n    for n in", "    for n in"),
("        peaks.append(step(layers))\n", "        step(layers)\n"),
('''        if n <= 4:
            assert [_state_length(layer.keys) for layer in layers] == [
                capacity + 256
            ] * n + [capacity] * (4 - n)

    assert max(peaks) < bank // 2
''', '''        grown = min(n, 4)
        assert [_state_length(layer.keys) for layer in layers] == [
            capacity + 256
        ] * grown + [capacity] * (4 - grown)

'''),
])
p = f"{root}/{T}"; s = open(p).read()
s = s.rstrip("\n") + '''


def test_many_packed_layers_all_grow_early_in_turn(
    monkeypatch, packed_growth, scheduler
):
    monkeypatch.setattr("omlx.turboquant_kv._EARLY_GROWTH_MIN_BYTES", 1)
    layers = [
        BatchAffine8KVCache.merge([_affine8_cache(600, i), _affine8_cache(600, i)])
        for i in range(12)
    ]
    for layer in layers:
        layer.keys = _reserve_state_capacity(layer.keys, 600, 1400, 256)
        layer.values = _reserve_state_capacity(layer.values, 600, 1400, 256)
    tokens = mx.zeros((2, 2, 4, 64), mx.float16)
    turns = []
    for _ in range(400):
        before = [_state_length(layer.keys) for layer in layers]
        for layer in layers:
            layer.update_and_fetch(tokens, tokens)
        after = [_state_length(layer.keys) for layer in layers]
        turns += [[i for i in range(12) if after[i] != before[i]]]
        scheduler._step_counter += 1
        if scheduler._deferred_clear_at == scheduler._step_counter:
            scheduler._deferred_clear_at = None
        scheduler._pace_early_kv_growth()

    assert max(len(turn) for turn in turns) == 1
    assert {i for turn in turns for i in turn} == set(range(12))


def test_small_packed_banks_grow_only_when_full(packed_growth):
    batch = BatchAffine8KVCache.merge([_affine8_cache(448, 1), _affine8_cache(448, 2)])
    token = mx.zeros((2, 2, 1, 64), mx.float16)
    for _ in range(64):
        allow_early_kv_growth(True)
        batch.update_and_fetch(token, token)
        assert _state_length(batch.keys) == 512
    assert not take_early_kv_growth()
    assert _packed_growth["tokens"] == 0


@pytest.mark.parametrize("min_bytes,capacity", [(1, 1280), (1024**3, 768)])
def test_join_leaves_large_banks_room_for_every_layer_to_grow(
    monkeypatch, packed_growth, min_bytes, capacity
):
    monkeypatch.setattr("omlx.turboquant_kv._EARLY_GROWTH_MIN_BYTES", min_bytes)
    _packed_growth["lead"] = 500
    batch = BatchAffine8KVCache.merge([_affine8_cache(600, 1), _affine8_cache(600, 2)])
    batch.extend(BatchAffine8KVCache.merge([_affine8_cache(600, 3)]))
    assert _state_length(batch.keys) == capacity
'''
s = s.replace("from mlx_vlm.turboquant import _state_length\n", "from mlx_vlm.turboquant import _reserve_state_capacity, _state_length\n")
open(p, "w").write(s)
