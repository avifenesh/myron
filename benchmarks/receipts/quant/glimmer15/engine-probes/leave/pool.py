import mlx.core as mx
MB=1<<20
def alloc(n): a=mx.ones((n*MB,),mx.uint8); mx.eval(a); return a
for small in (200,290,299,300):
    mx.synchronize(); mx.clear_cache()
    b=alloc(300); del b; mx.synchronize(); p=mx.get_cache_memory()
    c=alloc(small); print(small, "pool before", p//MB, "after", mx.get_cache_memory()//MB); del c
