"""Random seed helpers."""

from __future__ import annotations

import random

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency in Milestone 0
    torch = None


def set_global_seed(seed: int) -> None:
    """Set all common RNG seeds for deterministic behavior."""

    random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
