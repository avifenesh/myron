"""Which parameters get weight decay: the rule both runners share (HF Trainer.get_decay_parameter_names, 5.27.1)."""

from __future__ import annotations

import re

NO_DECAY_NAME_PATTERNS = tuple(
    re.compile(p) for p in (r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)")
)


def name_excluded_from_decay(name: str) -> bool:
    """True when a parameter's full name marks it as a bias or a normalization weight."""
    low = name.lower()
    return any(pat.search(low) for pat in NO_DECAY_NAME_PATTERNS)
