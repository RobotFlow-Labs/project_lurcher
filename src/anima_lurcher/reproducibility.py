"""Reproducibility helpers shared by training, eval, and API code paths.

The goal is to give every entrypoint a single deterministic seeding call so
LURCHER runs can be replayed exactly (paper comparison report, CI smoke,
and long-form training all need this).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Optional

DEFAULT_SEED = 42


@dataclass(frozen=True)
class SeedState:
    seed: int
    deterministic_torch: bool
    torch_available: bool
    numpy_available: bool


def set_global_seed(
    seed: int = DEFAULT_SEED,
    deterministic_torch: bool = True,
) -> SeedState:
    """Seed python, numpy, and torch (if available).

    Parameters
    ----------
    seed:
        Integer seed. Re-seeding with the same value MUST produce identical
        downstream random draws for eval/train smoke runs.
    deterministic_torch:
        If True and torch is installed, toggle the cuDNN deterministic flags.
        This is intentionally a best-effort call — some ops still fall back
        to non-deterministic kernels on CUDA, which we surface through the
        return value rather than raising.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    # PYTHONHASHSEED is read by the interpreter at startup, so setting it
    # here does NOT reseed hash randomization in the current process. It
    # only affects subprocesses spawned after this call (dataloader workers
    # via multiprocessing.spawn, shelled-out CLIs, etc.). For full hash
    # determinism launch with `PYTHONHASHSEED=<seed> python -m ...`.
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    numpy_available = False
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
        numpy_available = True
    except ImportError:
        pass

    torch_available = False
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # Best-effort: many CUDA ops still fall back to non-deterministic
            # kernels; warn_only keeps CPU smoke paths non-fatal.
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except (AttributeError, RuntimeError):
                pass
        torch_available = True
    except ImportError:
        pass

    return SeedState(
        seed=seed,
        deterministic_torch=deterministic_torch,
        torch_available=torch_available,
        numpy_available=numpy_available,
    )


def seed_from_env(default: Optional[int] = None) -> int:
    """Pull LURCHER_SEED from the environment, falling back to default."""
    raw = os.environ.get("LURCHER_SEED")
    if raw is None:
        return default if default is not None else DEFAULT_SEED
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"LURCHER_SEED must be an int, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"LURCHER_SEED must be non-negative, got {value}")
    return value
