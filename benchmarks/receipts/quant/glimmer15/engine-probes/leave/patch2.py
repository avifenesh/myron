import sys
root = sys.argv[1]
p = f"{root}/omlx/scheduler.py"; s = open(p).read()
for a, b in [
("""    self._omlx_extracted.append([weakref.ref(cache) for cache in row])
""", """    extracted = self.__dict__.setdefault("_omlx_extracted", {})
    extracted[idx] = [weakref.ref(cache) for cache in row]
"""),
("""    extracted, self._omlx_extracted = self._omlx_extracted, []
""", """    extracted = list(self.__dict__.pop("_omlx_extracted", {}).values())
"""),
("""    self._generation_batch._omlx_extracted = []
""", """    self._generation_batch.__dict__.pop("_omlx_extracted", None)
"""),
]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s)
