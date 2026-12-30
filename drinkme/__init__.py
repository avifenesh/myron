"""Compatibility name for code and commands written against the drinkme package.

drinkme's quantization code now lives in myron.quant. Importing drinkme.X returns
the same module object as myron.quant.X, and `python -m drinkme.X` runs it, so
receipts and scripts keep working.
"""
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

import myron.quant as _target

__path__ = []
__version__ = getattr(_target, "__version__", None)


def _real_spec(name):
    return importlib.util.find_spec("myron.quant" + name[len("drinkme"):])


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        real = _real_spec(name) if name.startswith("drinkme.") else None
        if real is None:
            return None
        # runpy sets __file__ and sys.argv[0] from the origin.
        spec = importlib.machinery.ModuleSpec(name, self, origin=real.origin)
        spec.submodule_search_locations = real.submodule_search_locations
        return spec

    def get_code(self, name):
        """What `python -m drinkme.X` runs."""
        real = _real_spec(name)
        return real.loader.get_code(real.name)

    def create_module(self, spec):
        module = importlib.import_module("myron.quant" + spec.name[len("drinkme"):])
        spec.loader_state = (module.__spec__, module.__loader__, module.__package__)
        return module

    def exec_module(self, module):
        # The import system stamped the drinkme spec on the shared module; put
        # the myron.quant identity back so relative imports keep resolving there.
        spec = module.__spec__
        module.__spec__, module.__loader__, module.__package__ = spec.loader_state


if not any(isinstance(f, _Alias) for f in sys.meta_path):
    sys.meta_path.insert(0, _Alias())


def __getattr__(name):
    return getattr(_target, name)
