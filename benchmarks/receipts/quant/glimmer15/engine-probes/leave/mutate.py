import sys
root, m = sys.argv[1:]
S, T = f"{root}/omlx/scheduler.py", f"{root}/omlx/turboquant_kv.py"
f, a, b = {
 "nodetach": (S, "            _detach_finished_row([row[i]() for row in self.extracted])\n", ""),
 "noflush": (S, "            BlockAwarePrefixCache._flush_restore_pool_if_over(_EARLY_GROWTH_MIN_BYTES)\n", ""),
 "nopop": (S, '    self._generation_batch.__dict__.pop("_omlx_extracted", None)\n', ""),
 "zerodetach": (S, "        copy = mx.array(value)\n", "        copy = mx.zeros_like(value)\n"),
 "nocut": (T, "            self._phys_end -= min_left_pad\n", ""),
 "oldorder": (T, """            self.keys = _filter_state(
                _slice_state_range(self.keys, min_left_pad, capacity), batch_indices
            )
            self.values = _filter_state(
                _slice_state_range(self.values, min_left_pad, capacity), batch_indices
            )
""", """            self.keys = _slice_state_range(_filter_state(self.keys, batch_indices), min_left_pad, capacity)
            self.values = _slice_state_range(_filter_state(self.values, batch_indices), min_left_pad, capacity)
"""),
}[m]
s = open(f).read(); assert s.count(a) == 1, (m, s.count(a)); open(f, "w").write(s.replace(a, b))
