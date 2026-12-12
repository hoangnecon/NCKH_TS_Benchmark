"""
Reproducibility and Seed Lock utilities for NCKH_TS (SPEC-009).

Official benchmarks strictly use the 3-seed protocol: OFFICIAL_SEEDS = (2026, 2027, 2028).
"""

from __future__ import annotations

import os
import random
from typing import Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

OFFICIAL_SEEDS: Tuple[int, ...] = (2026, 2027, 2028)


def validate_seed(seed: int, is_official: bool = True) -> int:
    """Validate that a seed conforms to SPEC-009 policy."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"Seed must be a non-negative integer, got {seed!r}.")
    if is_official and seed not in OFFICIAL_SEEDS:
        raise ValueError(
            f"Official run rejected invalid seed={seed}. "
            f"Allowed OFFICIAL_SEEDS={OFFICIAL_SEEDS}. "
            "Use is_official=False (exp_group='dev_*') for ad-hoc debug runs."
        )
    return seed


def set_seed(seed: int = 2026, deterministic: bool = True) -> int:
    """Set random seed for reproducibility across Python, NumPy, and PyTorch."""
    validate_seed(seed, is_official=False)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            if deterministic:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    return seed


def make_torch_generator(seed: int) -> "torch.Generator":
    """Create a deterministic torch.Generator for reproducible DataLoader shuffling."""
    if torch is None:
        raise ImportError("PyTorch is required to call make_torch_generator().")
    validate_seed(seed, is_official=False)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def seed_worker(worker_id: int) -> None:
    """Deterministic worker_init_fn for PyTorch DataLoader workers."""
    if torch is None:
        raise ImportError("PyTorch is required to call seed_worker().")
    worker_seed = torch.initial_seed() % (2**32)
    if np is not None:
        np.random.seed(worker_seed)
    random.seed(worker_seed)
