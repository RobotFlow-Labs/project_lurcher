"""Production hardening and observability helpers for LURCHER.

The module provides:

- `FallbackBackend`: resolve a backend with CPU fallback if CUDA/MLX
  raise on import or cannot instantiate.
- `HealthSnapshot` and `HealthTracker`: lightweight in-process counters
  for latency, throughput, and failure rate. These feed PRD-07's
  `/metrics` endpoint and the training report template.
- `ConfigHash`: deterministic SHA-256 over a config mapping so the
  reproducibility report can cite an exact configuration lock.
- `SelfCheck`: one-shot self-test used by the Docker healthcheck and
  the `--self-check` CLI flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional

from .device import resolve_backend
from .version import __version__


# ---------------------------------------------------------------------------
# Backend fallback
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FallbackBackend:
    backend: str
    torch_device: str
    reason: str


def resolve_with_fallback(requested: str = "auto") -> FallbackBackend:
    """Resolve a backend but always produce *something* safe to run on.

    Order of preference:
    1. The requested backend.
    2. 'cuda' if available.
    3. 'cpu' unconditional.
    """
    try:
        runtime = resolve_backend(requested)
        return FallbackBackend(
            backend=runtime.backend,
            torch_device=runtime.torch_device,
            reason="requested",
        )
    except (RuntimeError, ValueError):
        pass

    try:
        runtime = resolve_backend("cuda")
        return FallbackBackend(
            backend=runtime.backend,
            torch_device=runtime.torch_device,
            reason="cuda_fallback",
        )
    except (RuntimeError, ValueError):
        pass

    return FallbackBackend(backend="cpu", torch_device="cpu", reason="cpu_fallback")


# ---------------------------------------------------------------------------
# Health tracking
# ---------------------------------------------------------------------------


def _linear_percentile(sorted_values: List[float], q: float) -> float:
    """Linear-interpolated percentile (numpy-style) over a sorted list."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"percentile q must be in [0, 1], got {q}")
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


@dataclass
class HealthTracker:
    window: int = 128
    latencies_ms: Deque[float] = field(default_factory=deque)
    fps_samples: Deque[float] = field(default_factory=deque)
    failures: int = 0
    started_at: float = field(default_factory=time.time)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Rebuild deques with the configured window so maxlen is honoured
        # per-instance even when default_factory=deque was used.
        self.latencies_ms = deque(self.latencies_ms, maxlen=self.window)
        self.fps_samples = deque(self.fps_samples, maxlen=self.window)

    def record_success(self, latency_ms: float) -> None:
        if latency_ms < 0.0:
            raise ValueError("latency_ms must be non-negative")
        with self._lock:
            self.latencies_ms.append(float(latency_ms))
            if latency_ms > 0.0:
                self.fps_samples.append(1000.0 / float(latency_ms))

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1

    def reset(self) -> None:
        with self._lock:
            self.latencies_ms.clear()
            self.fps_samples.clear()
            self.failures = 0
            self.started_at = time.time()

    def snapshot(self) -> "HealthSnapshot":
        with self._lock:
            latencies = list(self.latencies_ms)
            fps_samples = list(self.fps_samples)
            failures = self.failures
            started_at = self.started_at

        if latencies:
            sorted_lat = sorted(latencies)
            p50 = _linear_percentile(sorted_lat, 0.5)
            p95 = _linear_percentile(sorted_lat, 0.95)
            avg = statistics.fmean(sorted_lat)
            maxv = sorted_lat[-1]
        else:
            p50 = p95 = avg = maxv = 0.0

        fps_avg = statistics.fmean(fps_samples) if fps_samples else 0.0
        total = len(latencies) + failures
        failure_rate = (failures / total) if total else 0.0
        uptime = time.time() - started_at

        return HealthSnapshot(
            count=len(latencies),
            failures=failures,
            failure_rate=round(failure_rate, 4),
            latency_p50_ms=round(p50, 3),
            latency_p95_ms=round(p95, 3),
            latency_avg_ms=round(avg, 3),
            latency_max_ms=round(maxv, 3),
            fps_avg=round(fps_avg, 2),
            uptime_sec=round(uptime, 1),
        )


@dataclass(frozen=True)
class HealthSnapshot:
    count: int
    failures: int
    failure_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_avg_ms: float
    latency_max_ms: float
    fps_avg: float
    uptime_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "failures": self.failures,
            "failure_rate": self.failure_rate,
            "latency_p50_ms": self.latency_p50_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "latency_avg_ms": self.latency_avg_ms,
            "latency_max_ms": self.latency_max_ms,
            "fps_avg": self.fps_avg,
            "uptime_sec": self.uptime_sec,
        }


# ---------------------------------------------------------------------------
# Config hashing
# ---------------------------------------------------------------------------


def config_hash(config: Mapping[str, Any]) -> str:
    """Return a short SHA-256 hash of a config mapping."""
    raw = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def git_commit_id(repo_root: Optional[Path] = None) -> str:
    root = Path(repo_root) if repo_root else Path.cwd()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Environment fingerprint
# ---------------------------------------------------------------------------


def environment_fingerprint() -> Dict[str, str]:
    try:
        import torch

        torch_version = torch.__version__
        cuda_available = str(bool(torch.cuda.is_available()))
        cuda_device_count = str(torch.cuda.device_count() if torch.cuda.is_available() else 0)
    except Exception:
        torch_version = "unavailable"
        cuda_available = "false"
        cuda_device_count = "0"

    return {
        "lurcher_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch_version,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "git_commit": git_commit_id(),
    }


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------


@dataclass
class SelfCheckResult:
    ok: bool
    backend: str
    details: Dict[str, Any]


def run_self_check(backend: str = "auto") -> SelfCheckResult:
    """Run a short end-to-end smoke check (build model + dummy forward)."""
    import torch

    from .infer import build_model_from_config

    runtime = resolve_with_fallback(backend)
    model = build_model_from_config()
    device = torch.device(runtime.torch_device)
    model.to(device).eval()
    template = torch.randn(1, 3, model.template_size, model.template_size, device=device)
    search = torch.randn(1, 3, model.search_size, model.search_size, device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(template, search)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    details = {
        "pred_boxes_shape": list(out.pred_boxes.shape),
        "score_map_shape": list(out.score_map.shape),
        "latency_ms": round(elapsed_ms, 3),
        "backend": runtime.backend,
        "fallback_reason": runtime.reason,
        "env": environment_fingerprint(),
    }
    ok = (
        tuple(out.pred_boxes.shape) == (1, 4)
        and out.score_map.numel() > 0
        and elapsed_ms >= 0.0
    )
    return SelfCheckResult(ok=ok, backend=runtime.backend, details=details)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LURCHER production utilities")
    parser.add_argument("--self-check", action="store_true", help="Run end-to-end smoke check")
    parser.add_argument("--backend", default="auto", help="Backend hint for self-check")
    parser.add_argument("--fingerprint", action="store_true", help="Print environment fingerprint")
    parser.add_argument(
        "--config-hash-from",
        type=Path,
        default=None,
        help="Print the short hash of a JSON config file",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.fingerprint:
        print(json.dumps(environment_fingerprint(), indent=2))
        return 0

    if args.config_hash_from is not None:
        data = json.loads(args.config_hash_from.read_text(encoding="utf-8"))
        print(config_hash(data))
        return 0

    if args.self_check:
        result = run_self_check(backend=args.backend)
        print(json.dumps({"ok": result.ok, **result.details}, indent=2))
        return 0 if result.ok else 1

    parser = argparse.ArgumentParser()
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
