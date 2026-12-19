import sys, threading, time
from pathlib import Path
import mlx.core as mx
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager

mx.set_default_device(mx.cpu)
scratch = Path(sys.argv[1])
m = PagedSSDCacheManager(cache_dir=scratch, max_size_bytes=64 * 1024**2)
data = [(mx.zeros((1, 4, 16, 32)), mx.ones((1, 4, 16, 32)))]
mx.eval(data[0][0], data[0][1])
gate = threading.Event()
orig = m._write_block_file
def slow(*a, **k):
    gate.wait(5)
    return orig(*a, **k)
m._write_block_file = slow
def save(i, replace=False):
    return m.save_block(block_hash=b"counter-check-%04d" % i, cache_data=data, token_count=16,
                        model_name="t", layer_cache_types=["KVCache"], layer_meta_states=[(16,)],
                        replace_existing=replace)
for i in range(6):
    assert save(i)
print("after 6 saves", m._pending_write_bytes, len(m._pending_write_buffers))
assert save(3, replace=True)
print("after replace of a pending block", m._pending_write_bytes, len(m._pending_write_buffers))
m.forget_block(b"counter-check-%04d" % 4)
m.delete_block(b"counter-check-%04d" % 5)
print("after forget+delete", m._pending_write_bytes, len(m._pending_write_buffers))
gate.set()
print("drained", m.wait_for_pending_writes(10), m._pending_write_bytes, len(m._pending_write_buffers))
m.close()
print("closed", m._pending_write_bytes)
