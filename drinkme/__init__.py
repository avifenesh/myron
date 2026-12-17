"""Compatibility name for code and commands written against the drinkme package.

drinkme's quantization code now lives in myron.quant. Importing drinkme.X returns
the same module object as myron.quant.X, so receipts and scripts keep working.
"""
import importlib
import importlib.abc
import importlib.util
import sys

import myron.quant as _target

__path__ = []
__version__ = getattr(_target, "__version__", None)


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name.startswith("drinkme."):
            return importlib.util.spec_from_loader(name, self)
        return None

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
