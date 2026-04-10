"""Backend/device utilities for mandatory dual-compute execution.

This module keeps backend selection explicit and deterministic:
- `mlx`: Apple Silicon development path
- `cuda`: NVIDIA training/inference path
- `cpu`: fallback path
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass


VALID_BACKENDS = ("auto", "mlx", "cuda", "cpu")


@dataclass(frozen=True)
class RuntimeDevice:
    backend: str
    torch_device: str
    mlx_enabled: bool



def _has_mlx() -> bool:
    try:
        import mlx.core as _mx  # noqa: F401

        return True
    except Exception:
        return False



def _has_torch_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False



def resolve_backend(requested: str = "auto") -> RuntimeDevice:
    if requested not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend '{requested}'. Expected one of {VALID_BACKENDS}.")

    env_backend = os.environ.get("ANIMA_BACKEND", "").strip().lower()
    requested_backend = env_backend or requested

    if requested_backend == "auto":
        if _has_mlx():
            requested_backend = "mlx"
        elif _has_torch_cuda():
            requested_backend = "cuda"
        else:
            requested_backend = "cpu"

    if requested_backend == "mlx":
        return RuntimeDevice(backend="mlx", torch_device="cpu", mlx_enabled=True)
    if requested_backend == "cuda":
        if not _has_torch_cuda():
            raise RuntimeError("CUDA backend requested but torch.cuda.is_available() is False.")
        return RuntimeDevice(backend="cuda", torch_device="cuda", mlx_enabled=False)

    return RuntimeDevice(backend="cpu", torch_device="cpu", mlx_enabled=False)



def add_backend_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        default="auto",
        choices=VALID_BACKENDS,
        help="Execution backend. 'auto' resolves in order: mlx -> cuda -> cpu.",
    )



def assert_backend_tolerance(backend_a: str, backend_b: str, fp16: bool = False) -> float:
    """Return mandated tolerance target for cross-backend checks."""
    if fp16:
        return 1e-2
    return 1e-4
