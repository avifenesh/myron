import sys
root = sys.argv[1]
def sub(path, pairs):
    p = f"{root}/{path}"; s = open(p).read()
    for a, b in pairs:
        assert s.count(a) == 1, (path, s.count(a), a[:60])
        s = s.replace(a, b)
    open(p, "w").write(s)

sub("omlx/turboquant_kv.py", [("""            ends = mx.array(self._row_ends)[batch_indices].reshape(-1).tolist()
        if self.keys is not None:
            self.keys = _filter_state(self.keys, batch_indices)
            self.values = _filter_state(self.values, batch_indices)
        self.offset""", """            ends = mx.array(self._row_ends)[batch_indices].reshape(-1).tolist()
        self.offset"""),
("""        if min_left_pad > 0:
            if self.keys is not None:
                # Keep the spare columns past the written end.
                capacity = _state_length(self.keys)
                self.keys = _slice_state_range(self.keys, min_left_pad, capacity)
                self.values = _slice_state_range(self.values, min_left_pad, capacity)
            self._phys_end""", """        if self.keys is not None:
            # Cut before the gather: a cut gather is a view, and MLX copies a view on write.
            # Keep the spare columns past the written end.
            capacity = _state_length(self.keys)
            self.keys = _filter_state(
                _slice_state_range(self.keys, min_left_pad, capacity), batch_indices
            )
            self.values = _filter_state(
                _slice_state_range(self.values, min_left_pad, capacity), batch_indices
            )
        if min_left_pad > 0:
            self._phys_end"""),
])

sub("omlx/scheduler.py", [
("import time\nfrom array import array\n", "import time\nimport weakref\nfrom array import array\n"),
("""from .patches.vlm_batch_kv_capacity import (
    allow""", """from .patches.vlm_batch_kv_capacity import (
    _EARLY_GROWTH_MIN_BYTES,
    allow"""),
("""    # mlx-lm: GenerationBatch.filter filters every layer before anything evaluates.
    def __iter__(self):
        for layer in list.__iter__(self):
            yield layer
            _eval_cache_layer(layer)


_original_generation_batch_filter = GenerationBatch.filter


def _patched_generation_batch_filter(self, keep):
    if len(keep) == len(self.uids):
        return _original_generation_batch_filter(self, keep)
    self.prompt_cache = _EvalEachLayer(self.prompt_cache)
    try:
        return _original_generation_batch_filter(self, keep)
    finally:
        self.prompt_cache = list(self.prompt_cache)


GenerationBatch.filter = _patched_generation_batch_filter
""", """    # mlx-lm: GenerationBatch.filter filters every layer before anything evaluates.
    def __init__(self, layers, extracted):
        super().__init__(layers)
        self.extracted = extracted

    def __iter__(self):
        for i, layer in enumerate(list.__iter__(self)):
            yield layer
            _detach_finished_row([row[i]() for row in self.extracted])
            _eval_cache_layer(layer)
            # Metal returns the old bank to the pool after the eval has returned.
            mx.synchronize()
            BlockAwarePrefixCache._flush_restore_pool_if_over(_EARLY_GROWTH_MIN_BYTES)


_original_generation_batch_extract_cache = GenerationBatch.extract_cache
_original_generation_batch_filter = GenerationBatch.filter
_original_batch_generator_extract_cache = BatchGenerator.extract_cache


def _patched_generation_batch_extract_cache(self, idx):
    row = _original_generation_batch_extract_cache(self, idx)
    self._omlx_extracted.append([weakref.ref(cache) for cache in row])
    return row


def _patched_generation_batch_filter(self, keep):
    extracted, self._omlx_extracted = self._omlx_extracted, []
    # With no row left, the finished rows are the only owners of the old batch.
    if not keep or len(keep) == len(self.uids):
        return _original_generation_batch_filter(self, keep)
    layers = self.prompt_cache
    self.prompt_cache = _EvalEachLayer(layers, extracted)
    try:
        return _original_generation_batch_filter(self, keep)
    finally:
        self.prompt_cache = layers


def _patched_batch_generator_extract_cache(self, uids):
    caches = _original_batch_generator_extract_cache(self, uids)
    # Snapshots taken between steps can be read by the store worker.
    self._generation_batch._omlx_extracted = []
    return caches


GenerationBatch.extract_cache = _patched_generation_batch_extract_cache
GenerationBatch.filter = _patched_generation_batch_filter
BatchGenerator.extract_cache = _patched_batch_generator_extract_cache
"""),
("""                if raw_cache is not None and len(self.uid_to_request_id) > 1:
                    with mx.stream(self._stream):
                        raw_cache = _detach_finished_row(raw_cache)
""", ""),
])
