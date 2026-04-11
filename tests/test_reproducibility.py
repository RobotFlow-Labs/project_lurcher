"""Tests for the reproducibility helpers and seeded eval runs."""

from __future__ import annotations

import random

import pytest

from anima_lurcher.eval import run_cli
from anima_lurcher.reproducibility import (
    DEFAULT_SEED,
    SeedState,
    seed_from_env,
    set_global_seed,
)


def test_set_global_seed_returns_state():
    state = set_global_seed(123)
    assert isinstance(state, SeedState)
    assert state.seed == 123


def test_set_global_seed_python_random_is_deterministic():
    set_global_seed(7)
    a = [random.random() for _ in range(5)]
    set_global_seed(7)
    b = [random.random() for _ in range(5)]
    assert a == b


def test_set_global_seed_rejects_negative():
    with pytest.raises(ValueError):
        set_global_seed(-1)


def test_seed_from_env_defaults(monkeypatch):
    monkeypatch.delenv("LURCHER_SEED", raising=False)
    assert seed_from_env() == DEFAULT_SEED
    assert seed_from_env(default=99) == 99


def test_seed_from_env_reads_env(monkeypatch):
    monkeypatch.setenv("LURCHER_SEED", "314")
    assert seed_from_env() == 314


def test_seed_from_env_rejects_non_int(monkeypatch):
    monkeypatch.setenv("LURCHER_SEED", "not-an-int")
    with pytest.raises(ValueError):
        seed_from_env()


def test_seed_from_env_rejects_negative(monkeypatch):
    monkeypatch.setenv("LURCHER_SEED", "-5")
    with pytest.raises(ValueError):
        seed_from_env()


def test_eval_cli_is_deterministic_across_runs(tmp_path):
    report_a = tmp_path / "report_a.md"
    report_b = tmp_path / "report_b.md"
    args_common = [
        "--dataset",
        "UAVDT",
        "--subset",
        "smoke",
        "--tracker",
        "identity",
        "--limit-sequences",
        "2",
        "--seed",
        "42",
    ]
    results_a = run_cli([*args_common, "--report-path", str(report_a)])
    results_b = run_cli([*args_common, "--report-path", str(report_b)])

    assert len(results_a) == 1
    assert len(results_b) == 1
    a = results_a[0]
    b = results_b[0]
    assert a.precision == pytest.approx(b.precision, rel=1e-9)
    assert a.success == pytest.approx(b.success, rel=1e-9)
    assert a.num_sequences == b.num_sequences
    assert a.num_frames == b.num_frames


def test_eval_cli_seed_flag_is_plumbed_through(tmp_path):
    report = tmp_path / "seeded.md"
    results = run_cli(
        [
            "--dataset",
            "UAVDT",
            "--subset",
            "smoke",
            "--tracker",
            "identity",
            "--limit-sequences",
            "2",
            "--seed",
            "123",
            "--report-path",
            str(report),
        ]
    )
    assert len(results) == 1
    # identity tracker → precision 100, success 100 on synthetic set
    assert results[0].precision == pytest.approx(100.0, rel=1e-3)
    assert results[0].success == pytest.approx(100.0, rel=1e-3)
