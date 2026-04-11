"""Smoke tests for the LURCHER FastAPI serving layer.

These tests intentionally avoid the real FastAPI TestClient to keep the
dependency surface minimal. They exercise the internal model holder and
latency tracker, which is what actually matters for serving correctness.
"""

from __future__ import annotations

import pytest
import torch

from anima_lurcher import api as api_module
from anima_lurcher.api import (
    _LatencyTracker,
    _ModelHolder,
    _random_frame,
    _tensor_from_list,
)


def test_latency_tracker_records_and_snapshots():
    tracker = _LatencyTracker(capacity=8)
    for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        tracker.record(v)
    snap = tracker.snapshot()
    assert snap["count"] == 5
    assert snap["p50"] == 3.0
    assert snap["max"] == 5.0
    assert snap["avg"] == 3.0


def test_latency_tracker_capacity_caps_ring_buffer():
    tracker = _LatencyTracker(capacity=4)
    for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
        tracker.record(v)
    snap = tracker.snapshot()
    assert snap["count"] == 4
    assert snap["max"] == 6.0


def test_latency_tracker_empty_snapshot():
    tracker = _LatencyTracker()
    snap = tracker.snapshot()
    assert snap == {
        "count": 0,
        "p50": 0.0,
        "p95": 0.0,
        "avg": 0.0,
        "max": 0.0,
        "failures": 0,
    }


def test_latency_tracker_tracks_failures_independently():
    tracker = _LatencyTracker()
    tracker.record(5.0)
    tracker.record_failure()
    tracker.record_failure()
    snap = tracker.snapshot()
    assert snap["count"] == 1
    assert snap["failures"] == 2


def test_latency_tracker_reset_wipes_failures_and_samples():
    tracker = _LatencyTracker()
    tracker.record(5.0)
    tracker.record_failure()
    tracker.reset()
    snap = tracker.snapshot()
    assert snap["count"] == 0
    assert snap["failures"] == 0


def test_latency_tracker_rejects_negative_latency():
    tracker = _LatencyTracker()
    with pytest.raises(ValueError):
        tracker.record(-0.5)


def test_tensor_from_list_enforces_shape():
    data = [[[[0.0] * 4] * 4] * 3]
    tensor = _tensor_from_list(data, (1, 3, 4, 4))
    assert tensor.shape == (1, 3, 4, 4)


def test_tensor_from_list_rejects_bad_shape():
    data = [[[[0.0] * 3] * 4] * 3]
    with pytest.raises(ValueError):
        _tensor_from_list(data, (1, 3, 4, 4))


def test_random_frame_matches_size():
    t = _random_frame(size=128)
    assert t.shape == (1, 3, 128, 128)
    assert t.dtype == torch.float32


def test_holder_loads_and_predicts_random_batch():
    holder = _ModelHolder(backend_override="cpu")
    holder.load()
    assert holder.loaded is True
    assert holder.model is not None
    t_size = holder.model.template_size
    s_size = holder.model.search_size
    template = _random_frame(t_size)
    search = _random_frame(s_size)
    result = holder.predict(template, search)
    assert "pred_boxes" in result
    assert len(result["pred_boxes"]) == 1
    assert len(result["pred_boxes"][0]) == 4
    assert result["latency_ms"] >= 0.0
    assert result["backend"] == "cpu"


def test_holder_latency_tracker_populates():
    holder = _ModelHolder(backend_override="cpu")
    holder.load()
    t_size = holder.model.template_size
    s_size = holder.model.search_size
    for _ in range(3):
        holder.predict(_random_frame(t_size), _random_frame(s_size))
    snap = holder.latency.snapshot()
    assert snap["count"] == 3
    assert snap["avg"] > 0.0


def test_get_holder_is_singleton():
    a = api_module.get_holder()
    b = api_module.get_holder()
    assert a is b


def test_build_app_returns_fastapi_when_available():
    pytest.importorskip("fastapi")
    app = api_module.build_app()
    assert app is not None
    routes = {r.path for r in app.routes}
    assert "/health" in routes
    assert "/ready" in routes
    assert "/predict" in routes
    assert "/predict/b64" in routes
    assert "/info" in routes
    assert "/metrics" in routes


def test_predict_endpoint_rejects_partial_tensors():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    app = api_module.build_app()
    with TestClient(app) as client:
        # only template provided → must 400
        resp = client.post("/predict", json={"template": [[[[0.0]]]], "search": None})
        assert resp.status_code == 400
        assert "both" in resp.json()["detail"].lower()


def test_predict_endpoint_random_path():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    app = api_module.build_app()
    with TestClient(app) as client:
        resp = client.post("/predict", json={"use_random": True})
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["pred_boxes"]) == 1
        assert body["latency_ms"] >= 0.0


def test_health_and_metrics_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    app = api_module.build_app()
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["module"] == "LURCHER"

        m = client.get("/metrics")
        assert m.status_code == 200
        body = m.json()
        assert "latency_ms" in body
        assert "loaded" in body


def test_ready_endpoint_returns_ok_after_lifespan_load():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    app = api_module.build_app()
    with TestClient(app) as client:
        r = client.get("/ready")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ready"
        assert body["backend"] in {"cpu", "cuda", "mlx"}


def test_info_endpoint_reports_paper_block():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    app = api_module.build_app()
    with TestClient(app) as client:
        r = client.get("/info")
        assert r.status_code == 200
        body = r.json()
        assert body["module"] == "LURCHER"
        assert "paper" in body
        assert "arxiv" in body["paper"]
        assert body["paper"]["arxiv"]  # non-empty
        assert "latency_ms" in body


def test_predict_b64_endpoint_rejects_garbage():
    pytest.importorskip("fastapi")
    pytest.importorskip("PIL")
    from fastapi.testclient import TestClient

    app = api_module.build_app()
    with TestClient(app) as client:
        resp = client.post(
            "/predict/b64",
            json={"template_b64": "not-base64-at-all", "search_b64": "also-junk"},
        )
        assert resp.status_code == 400
        assert "decode" in resp.json()["detail"].lower()


def test_predict_b64_endpoint_accepts_valid_png():
    pytest.importorskip("fastapi")
    PIL = pytest.importorskip("PIL")  # noqa: F841
    from io import BytesIO
    from PIL import Image
    from fastapi.testclient import TestClient

    def _make_b64_png(size: int = 32) -> str:
        img = Image.new("RGB", (size, size), (10, 20, 30))
        buf = BytesIO()
        img.save(buf, format="PNG")
        import base64 as _b64
        return _b64.b64encode(buf.getvalue()).decode("ascii")

    app = api_module.build_app()
    with TestClient(app) as client:
        resp = client.post(
            "/predict/b64",
            json={"template_b64": _make_b64_png(), "search_b64": _make_b64_png()},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["pred_boxes"]) == 1
        assert body["latency_ms"] >= 0.0
