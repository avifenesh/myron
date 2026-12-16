"""Static train/eval policy for ordinary PyTorch module graphs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from graphlib import CycleError, TopologicalSorter

from torch import nn


class ModuleModes:
    """Capture explicit flags independently of requires_grad and parameter groups.

    Keep one entry per object. A child shared by two parents must be restored after
    *both* recursive train() calls. Object IDs are local only; the checkpoint binds
    module names, types, child relationships and flags in registration order.
    """

    def __init__(self, model: nn.Module) -> None:
        named = list(model.named_modules())
        positions = {id(module): i for i, (_, module) in enumerate(named)}
        graph: TopologicalSorter[int] = TopologicalSorter()
        layout = []
        self._edges = []
        for i, (name, module) in enumerate(named):
            if type(module.training) is not bool:
                raise ValueError(f"Expected a bool training flag for module {name!r}")
            graph.add(i)
            children = []
            # named_children() elides aliases. Preserve every registered edge.
            for slot, child in module._modules.items():
                index = None if child is None else positions[id(child)]
                if index is not None:
                    graph.add(index, i)
                children.append((slot, index))
            cls = type(module)
            layout.append(
                (name, cls.__module__, cls.__qualname__, module.training, children)
            )
            self._edges.append((module, self._links(module)))
        try:
            order = tuple(graph.static_order())
        except CycleError as exc:
            raise ValueError("Cannot preserve cyclic module modes") from exc
        self._ordered = tuple((named[i][1], named[i][1].training) for i in order)
        raw = json.dumps(layout, separators=(",", ":")).encode()
        self.identity = hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _links(module: nn.Module) -> tuple[tuple[str, int], ...]:
        return tuple((name, id(child)) for name, child in module._modules.items())

    def _check_structure(self, model: nn.Module) -> None:
        if model is not self._ordered[0][0] or any(
            self._links(module) != links for module, links in self._edges
        ):
            raise ValueError(
                "The module graph changed after the mode policy was captured"
            )

    def verify(self, model: nn.Module) -> None:
        self._check_structure(model)
        if any(module.training is not flag for module, flag in self._ordered):
            raise ValueError("The configured module training modes changed")

    def restore(self, model: nn.Module) -> None:
        self._check_structure(model)
        for module, flag in self._ordered:
            if module.training is not flag:
                module.train(flag)
        if any(module.training is not flag for module, flag in self._ordered):
            raise ValueError("Could not restore module training modes")

    @contextmanager
    def preserved(self, model: nn.Module) -> Iterator[None]:
        """Restore flags even if a parity check, evaluation or best save fails."""
        self.verify(model)
        try:
            yield
        finally:
            self.restore(model)
