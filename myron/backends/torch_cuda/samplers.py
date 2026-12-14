"""Length-Matched DP Group Sampler eliminating multi-GPU rank straggler bubbles."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class PaddingReport:
    num_steps: int
    active_tokens: int
    padded_capacity_tokens: int
    straggler_bubble_fraction: float


def measure_step_bubble(
    ordered_indices: Sequence[int],
    lengths: Sequence[int],
    world_size: int,
    per_rank_batch_size: int,
) -> PaddingReport:
    step_span = world_size * per_rank_batch_size
    n_steps = len(ordered_indices) // step_span
    active = 0
    capacity = 0
    for s in range(n_steps):
        chunk = ordered_indices[s * step_span : (s + 1) * step_span]
        rank_loads = []
        for r in range(world_size):
            r_slice = chunk[r * per_rank_batch_size : (r + 1) * per_rank_batch_size]
            max_l = max(lengths[i] for i in r_slice)
            rank_loads.append(max_l * per_rank_batch_size)
            active += sum(lengths[i] for i in r_slice)
        # All ranks wait at NCCL all_reduce barrier for the slowest rank in the step
        slowest_rank = max(rank_loads)
        capacity += slowest_rank * world_size

    bubble = 1.0 - (active / max(1, capacity))
    return PaddingReport(
        num_steps=n_steps,
        active_tokens=active,
        padded_capacity_tokens=capacity,
        straggler_bubble_fraction=bubble,
    )


class LengthMatchedGroupSampler:
    """Forms world_size * per_rank_batch_size length-matched tuples, then shuffles tuples per epoch."""

    def __init__(
        self,
        lengths: Sequence[int],
        world_size: int = 1,
        per_rank_batch_size: int = 1,
        seed: int = 42,
        window_multiplier: int = 64,
    ) -> None:
        if world_size < 1 or per_rank_batch_size < 1:
            raise ValueError("world_size and per_rank_batch_size must be >= 1")
        self.lengths = list(lengths)
        self.world_size = world_size
        self.per_rank_batch_size = per_rank_batch_size
        self.seed = seed
        self.window_multiplier = max(4, window_multiplier)

    def build_epoch_order(self, epoch: int = 0) -> list[int]:
        rng = random.Random(self.seed + epoch * 100_003)
        n = len(self.lengths)
        step_span = self.world_size * self.per_rank_batch_size
        usable = (n // step_span) * step_span
        if usable == 0:
            return []

        pool = list(range(n))
        rng.shuffle(pool)
        pool = pool[:usable]

        # Sort inside mega-windows (or whole pool when window covers dataset) to preserve stochasticity
        # while keeping sequences within each global DDP step tightly length-matched.
        win = step_span * self.window_multiplier
        groups: list[list[int]] = []
        for w0 in range(0, usable, win):
            sub = pool[w0 : min(usable, w0 + win)]
            sub.sort(key=lambda idx: self.lengths[idx], reverse=True)
            for g0 in range(0, len(sub), step_span):
                grp = sub[g0 : g0 + step_span]
                if len(grp) == step_span:
                    groups.append(grp)

        rng.shuffle(groups)
        flat: list[int] = []
        for grp in groups:
            flat.extend(grp)
        return flat

    def rank_batches(self, rank: int, epoch: int = 0) -> list[list[int]]:
        if not (0 <= rank < self.world_size):
            raise ValueError(f"Invalid rank {rank} for world_size {self.world_size}")
        order = self.build_epoch_order(epoch)
        step_span = self.world_size * self.per_rank_batch_size
        out: list[list[int]] = []
        for s0 in range(0, len(order), step_span):
            step_grp = order[s0 : s0 + step_span]
            # Interleave across ranks (idx % world_size) so adjacent sorted lengths split evenly
            out.append(step_grp[rank :: self.world_size])
        return out
