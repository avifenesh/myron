import gc, json, sys, time, threading, importlib
import mlx.core as mx, omlx
from omlx import scheduler as S
from omlx.affine4 import Affine8KVCache, BatchAffine8KVCache
T=int(sys.argv[1]); reps=int(sys.argv[2]); N,H,D=13,2,128
gen=importlib.import_module("mlx_lm.generate")
def row(n):
    c=Affine8KVCache()
    for s in range(0,n,16384):
        m=min(16384,n-s); k=mx.random.normal((1,H,m,D)).astype(mx.float16); c.update_and_fetch(k,k); mx.eval(c.keys,c.values)
    return c
out=dict(b=omlx.__file__.split("/")[-3],T=T,runs=[])
for r in range(reps):
    a=[]; b=[]
    for i in range(N):
        a.append(BatchAffine8KVCache.merge([row(T),row(T)])); b.append(row(T)); gc.collect(); mx.synchronize(); mx.clear_cache()
    base=mx.get_active_memory(); peak=[0]; stop=[False]
    def w():
        while not stop[0]: peak[0]=max(peak[0],mx.get_active_memory()+mx.get_cache_memory()); time.sleep(.0005)
    th=threading.Thread(target=w); th.start()
    t=time.perf_counter(); g=gen._extend_cache(a,b); mx.synchronize(); t1=time.perf_counter()
    x=mx.zeros((3,H,1,D),mx.float16)
    for c in g: c.update_and_fetch(x,x)
    mx.eval([(c.keys,c.values) for c in g]); t2=time.perf_counter(); stop[0]=True; th.join()
    out["runs"].append([round((t1-t)*1e3),round((t2-t1)*1e3,1),round((peak[0]-base)/1e9,2)]); del g,a,b; gc.collect(); mx.synchronize(); mx.clear_cache()
print(json.dumps(out))
