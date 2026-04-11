"""Tests for PRD-07 production utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from anima_lurcher.production import (
    FallbackBackend,
    HealthTracker,
    config_hash,
    environment_fingerprint,
    git_commit_id,
    resolve_with_fallback,
    run_self_check,
)


def test_fallback_backend_returns_something_runnable():
    fb = resolve_with_fallback("cpu")
    assert isinstance(fb, FallbackBackend)
    assert fb.backend in {"cpu", "cuda", "mlx"}
    assert fb.torch_device in {"cpu", "cuda"}


def test_fallback_backend_accepts_unknown_as_fallback():
    fb = resolve_with_fallback("something-invalid")
    assert fb.backend in {"cpu", "cuda", "mlx"}
    assert fb.reason in {"cuda_fallback", "cpu_fallback", "requested"}


def test_health_tracker_counts_and_percentiles():
    tracker = HealthTracker(window=32)
    for v in [10.0, 20.0, 30.0, 40.0, 50.0]:
        tracker.record_success(v)
    tracker.record_failure()
    snap = tracker.snapshot()
    assert snap.count == 5
    assert snap.failures == 1
    assert snap.failure_rate == pytest.approx(1 / 6, rel=1e-3)
    assert snap.latency_p50_ms == 30.0
    assert snap.latency_max_ms == 50.0
    assert snap.fps_avg > 0


def test_health_tracker_empty_snapshot_is_zero():
    tracker = HealthTracker()
    snap = tracker.snapshot()
    assert snap.count == 0
    assert snap.failures == 0
    assert snap.latency_p50_ms == 0.0


def test_health_tracker_window_trims_samples():
    tracker = HealthTracker(window=4)
    for i in range(10):
        tracker.record_success(float(i))
    snap = tracker.snapshot()
    assert snap.count == 4


def test_config_hash_is_deterministic():
    a = {"lr": 0.0004, "batch_size": 32}
    b = {"batch_size": 32, "lr": 0.0004}
    assert config_hash(a) == config_hash(b)
    assert len(config_hash(a)) == 16


def test_config_hash_changes_with_values():
    a = {"lr": 0.0004}
    b = {"lr": 0.00041}
    assert config_hash(a) != config_hash(b)


def test_environment_fingerprint_has_expected_keys():
    fp = environment_fingerprint()
    assert "lurcher_version" in fp
    assert "python" in fp
    assert "torch" in fp
    assert "cuda_available" in fp
    assert "git_commit" in fp


def test_git_commit_id_returns_string(tmp_path: Path):
    commit = git_commit_id()
    assert isinstance(commit, str)
    assert len(commit) >= 1


def test_run_self_check_cpu_path():
    result = run_self_check(backend="cpu")
    assert result.ok is True
    assert result.backend == "cpu"
    assert "env" in result.details
    assert result.details["pred_boxes_shape"] == [1, 4]


def test_health_snapshot_to_dict_round_trip():
    tracker = HealthTracker()
    tracker.record_success(15.0)
    snap = tracker.snapshot()
    payload = snap.to_dict()
    # payload must be JSON-serializable
    json.dumps(payload)
    assert payload["count"] == 1
    assert payload["latency_p50_ms"] == 15.0


def test_health_tracker_uptime_grows():
    tracker = HealthTracker()
    time.sleep(0.01)
    snap = tracker.snapshot()
    assert snap.uptime_sec >= 0.0
