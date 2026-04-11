"""FastAPI serving layer for LURCHER LGTrackLite.

Endpoints:
- GET  /health       — liveness (always 200 when the process is alive)
- GET  /ready        — readiness (200 only once the model is loaded)
- GET  /info         — module metadata (paper, version, backend, config)
- POST /predict      — run a single template/search inference
- POST /predict/b64  — run inference using base64-encoded PNG/JPEG frames

The app instantiates a single LGTrackLite on startup and reuses it for
subsequent requests. Frames can be supplied either as raw tensors
(encoded JSON) or as base64 images. Response times are tracked for a
simple p50/p95 latency counter consumed by the production hardening
module (PRD-07).
"""

from __future__ import annotations

import base64
import io
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Deque, Iterator, List, Optional

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field
    _HAS_FASTAPI = True
except Exception:  # pragma: no cover
    _HAS_FASTAPI = False

import numpy as np
import torch

from .config import load_config
from .device import resolve_backend
from .infer import build_model_from_config
from .version import __version__


@dataclass
class _LatencyTracker:
    """Thread-safe latency ring buffer for simple percentile reporting."""

    capacity: int = 256
    _samples: Deque[float] = field(default_factory=deque)
    _failures: int = 0
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._samples = deque(self._samples, maxlen=self.capacity)

    def record(self, value_ms: float) -> None:
        if value_ms < 0.0:
            raise ValueError("latency must be non-negative")
        with self._lock:
            self._samples.append(value_ms)

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._failures = 0

    def snapshot(self) -> dict:
        with self._lock:
            samples = list(self._samples)
            failures = self._failures
        if not samples:
            return {
                "count": 0,
                "p50": 0.0,
                "p95": 0.0,
                "avg": 0.0,
                "max": 0.0,
                "failures": failures,
            }
        samples_sorted = sorted(samples)
        n = len(samples_sorted)

        def q(ratio: float) -> float:
            pos = ratio * (n - 1)
            lo = int(pos)
            hi = min(lo + 1, n - 1)
            frac = pos - lo
            return samples_sorted[lo] * (1.0 - frac) + samples_sorted[hi] * frac

        return {
            "count": n,
            "p50": round(q(0.50), 3),
            "p95": round(q(0.95), 3),
            "avg": round(sum(samples_sorted) / n, 3),
            "max": round(samples_sorted[-1], 3),
            "failures": failures,
        }


class _ModelHolder:
    """Lazy singleton wrapping the tracker model + its backend device."""

    def __init__(self, backend_override: Optional[str] = None) -> None:
        self.backend_override = backend_override
        self.model = None
        self.device = torch.device("cpu")
        self.backend = "cpu"
        self.loaded = False
        self.cfg = None
        self.latency = _LatencyTracker()

    def load(self) -> None:
        if self.loaded:
            return
        requested = self.backend_override or os.environ.get("LURCHER_BACKEND", "auto")
        runtime = resolve_backend(requested)
        self.backend = runtime.backend
        self.device = torch.device(runtime.torch_device)
        self.cfg = load_config()
        model = build_model_from_config().to(self.device)
        model.eval()
        self.model = model
        self.loaded = True

    def predict(self, template: torch.Tensor, search: torch.Tensor) -> dict:
        if not self.loaded or self.model is None:
            raise RuntimeError("Model is not loaded. Call load() first.")
        template = template.to(self.device)
        search = search.to(self.device)
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out = self.model(template, search)
        except Exception:
            self.latency.record_failure()
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.latency.record(elapsed_ms)

        return {
            "pred_boxes": out.pred_boxes.detach().cpu().tolist(),
            "score_map_shape": list(out.score_map.shape),
            "latency_ms": round(elapsed_ms, 3),
            "backend": self.backend,
        }


HOLDER: Optional[_ModelHolder] = None


def get_holder() -> _ModelHolder:
    global HOLDER
    if HOLDER is None:
        HOLDER = _ModelHolder()
    return HOLDER


def _decode_base64_image(b64: str, size: int) -> torch.Tensor:
    """Decode a base64 PNG/JPEG into a [1,3,size,size] tensor in [0, 1]."""
    try:
        from PIL import Image  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PIL is required to decode base64 images") from exc

    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


def _tensor_from_list(data: list, expected_shape: tuple) -> torch.Tensor:
    tensor = torch.tensor(data, dtype=torch.float32)
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Tensor shape mismatch. Expected {expected_shape}, got {tuple(tensor.shape)}."
        )
    return tensor


def _random_frame(size: int) -> torch.Tensor:
    return torch.randn(1, 3, size, size)


if _HAS_FASTAPI:

    class PredictRequest(BaseModel):
        template: Optional[List] = Field(
            default=None,
            description="[1,3,template_size,template_size] float tensor as nested list.",
        )
        search: Optional[List] = Field(
            default=None,
            description="[1,3,search_size,search_size] float tensor as nested list.",
        )
        use_random: bool = Field(
            default=False,
            description="If true, ignore template/search and use random tensors (smoke path).",
        )

    class PredictBase64Request(BaseModel):
        template_b64: str = Field(..., description="Base64 template frame (PNG or JPEG).")
        search_b64: str = Field(..., description="Base64 search frame (PNG or JPEG).")


def build_app():  # type: ignore[no-untyped-def]
    if not _HAS_FASTAPI:
        raise RuntimeError(
            "FastAPI is not installed. Install with: pip install 'fastapi>=0.115' 'uvicorn>=0.30' pillow"
        )

    @asynccontextmanager
    async def lifespan(app):  # type: ignore[no-untyped-def]
        holder = get_holder()
        holder.load()
        yield

    app = FastAPI(
        title="LURCHER Tracking API",
        version=__version__,
        description="Layer-Guided UAV Tracking inference service.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health():  # type: ignore[no-untyped-def]
        return {"status": "ok", "module": "LURCHER", "version": __version__}

    @app.get("/ready")
    def ready():  # type: ignore[no-untyped-def]
        holder = get_holder()
        if not holder.loaded:
            return JSONResponse(status_code=503, content={"status": "loading"})
        return {"status": "ready", "backend": holder.backend}

    @app.get("/info")
    def info():  # type: ignore[no-untyped-def]
        holder = get_holder()
        if holder.cfg is None:
            holder.load()
        cfg = holder.cfg
        assert cfg is not None
        return {
            "module": "LURCHER",
            "version": __version__,
            "paper": {
                "title": cfg.paper.title,
                "arxiv": cfg.paper.arxiv_id,
                "github": cfg.paper.github,
            },
            "backend": holder.backend,
            "latency_ms": holder.latency.snapshot(),
        }

    @app.get("/metrics")
    def metrics():  # type: ignore[no-untyped-def]
        holder = get_holder()
        return {
            "latency_ms": holder.latency.snapshot(),
            "backend": holder.backend,
            "loaded": holder.loaded,
        }

    @app.post("/predict")
    def predict(req: PredictRequest):  # type: ignore[no-untyped-def]
        holder = get_holder()
        if not holder.loaded:
            holder.load()
        if holder.model is None:
            raise HTTPException(status_code=503, detail="model not loaded")

        t_size = holder.model.template_size
        s_size = holder.model.search_size

        if req.use_random:
            template = _random_frame(t_size)
            search = _random_frame(s_size)
        elif req.template is None and req.search is None:
            template = _random_frame(t_size)
            search = _random_frame(s_size)
        elif req.template is None or req.search is None:
            raise HTTPException(
                status_code=400,
                detail="template and search must both be provided, or both omitted with use_random=true",
            )
        else:
            try:
                template = _tensor_from_list(req.template, (1, 3, t_size, t_size))
                search = _tensor_from_list(req.search, (1, 3, s_size, s_size))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return holder.predict(template, search)

    @app.post("/predict/b64")
    def predict_b64(req: PredictBase64Request):  # type: ignore[no-untyped-def]
        holder = get_holder()
        if not holder.loaded:
            holder.load()
        if holder.model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        try:
            template = _decode_base64_image(req.template_b64, holder.model.template_size)
            search = _decode_base64_image(req.search_b64, holder.model.search_size)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"image decode failed: {exc}") from exc
        return holder.predict(template, search)

    return app


def frame_batches(template_size: int, search_size: int, n: int = 1) -> Iterator[torch.Tensor]:
    """Helper used by load tests."""
    for _ in range(n):
        yield _random_frame(template_size), _random_frame(search_size)


if _HAS_FASTAPI:
    app = build_app()
else:  # pragma: no cover
    app = None
