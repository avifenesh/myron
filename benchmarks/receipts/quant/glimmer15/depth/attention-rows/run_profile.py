"""Run the depth profiler on the engine on the import path, optionally with another omlx/affine4.py swapped in.

usage: run_profile.py PROFILER.py [--affine4 FILE] PROFILER ARGUMENTS...
"""
import importlib.util
import runpy
import sys

profiler = sys.argv[1]
del sys.argv[1]
if sys.argv[1] == "--affine4":
    path = sys.argv[2]
    del sys.argv[1:3]
    import omlx

    spec = importlib.util.spec_from_file_location("omlx.affine4", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["omlx.affine4"] = module
    spec.loader.exec_module(module)
    omlx.affine4 = module
    print("affine4 from", module.__file__, "rows kernel:", hasattr(module, "_MPP_ROWS_SOURCE"), flush=True)
sys.argv[0] = profiler
runpy.run_path(profiler, run_name="__main__")
