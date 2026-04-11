"""Sanity tests for LURCHER eval metric math and dataset adapters."""

from __future__ import annotations

from pathlib import Path

import pytest

from anima_lurcher.data.uav_eval import (
    BBox,
    Sequence,
    SequenceFrame,
    SUPPORTED_DATASETS,
    UAVEvalDataset,
    iter_synthetic_sequences,
    load_sequences,
)
from anima_lurcher.eval import (
    PAPER_METRICS,
    compare_to_paper,
    evaluate_dataset,
    evaluate_sequence,
    first_frame_tracker,
    identity_tracker,
    precision_at_pixel,
    success_auc,
    write_report,
)


def test_iou_identity_is_one():
    box = BBox(10.0, 10.0, 20.0, 20.0)
    assert pytest.approx(box.iou(box), rel=1e-6) == 1.0


def test_iou_disjoint_is_zero():
    a = BBox(0.0, 0.0, 10.0, 10.0)
    b = BBox(100.0, 100.0, 10.0, 10.0)
    assert a.iou(b) == 0.0


def test_center_distance_symmetric():
    a = BBox(0.0, 0.0, 10.0, 10.0)
    b = BBox(10.0, 0.0, 10.0, 10.0)
    d_ab = a.center_distance(b)
    d_ba = b.center_distance(a)
    assert pytest.approx(d_ab, rel=1e-6) == d_ba
    assert pytest.approx(d_ab, rel=1e-6) == 10.0


def test_precision_perfect_tracker_is_100():
    gt = [BBox(x=0.0, y=0.0, w=10.0, h=10.0) for _ in range(10)]
    pred = list(gt)
    assert precision_at_pixel(pred, gt) == 100.0


def test_precision_far_tracker_is_zero():
    gt = [BBox(x=0.0, y=0.0, w=10.0, h=10.0) for _ in range(5)]
    pred = [BBox(x=500.0, y=500.0, w=10.0, h=10.0) for _ in range(5)]
    assert precision_at_pixel(pred, gt, threshold_px=20.0) == 0.0


def test_success_auc_perfect_is_100():
    gt = [BBox(x=0.0, y=0.0, w=10.0, h=10.0) for _ in range(4)]
    pred = list(gt)
    assert success_auc(pred, gt) == 100.0


def test_success_auc_handles_unequal_boxes():
    gt = [BBox(x=0.0, y=0.0, w=10.0, h=10.0)]
    pred = [BBox(x=5.0, y=0.0, w=10.0, h=10.0)]
    score = success_auc(pred, gt)
    assert 0.0 < score < 100.0


def test_synthetic_dataset_smoke_runs():
    dataset = iter_synthetic_sequences(dataset="UAVDT", num_sequences=2, frames_per_sequence=8)
    assert len(dataset) == 2
    for seq in dataset:
        assert len(seq.frames) == 8
        assert seq.dataset == "UAVDT"
        for frame in seq.frames:
            box = frame.gt_box
            assert box.w > 0 and box.h > 0


def test_identity_tracker_is_paper_upper_bound():
    dataset = iter_synthetic_sequences(dataset="UAVDT", num_sequences=2, frames_per_sequence=8)
    result = evaluate_dataset(dataset, identity_tracker)
    assert result.precision == 100.0
    assert result.success == 100.0
    assert result.num_sequences == 2
    assert result.num_frames == 16


def test_first_frame_tracker_is_not_upper_bound():
    dataset = iter_synthetic_sequences(dataset="DTB70", num_sequences=1, frames_per_sequence=8)
    result = evaluate_dataset(dataset, first_frame_tracker)
    assert result.precision < 100.0
    assert result.success < 100.0


def test_evaluate_sequence_counts_frames():
    dataset = iter_synthetic_sequences(dataset="UAV123", num_sequences=1, frames_per_sequence=5)
    seq = next(iter(dataset))
    res = evaluate_sequence(seq, identity_tracker)
    assert res.num_frames == 5
    assert res.fps >= 0.0


def test_paper_comparison_produces_delta_keys():
    dataset = iter_synthetic_sequences(dataset="UAVDT", num_sequences=1, frames_per_sequence=4)
    result = evaluate_dataset(dataset, identity_tracker)
    delta = compare_to_paper(result)
    assert "paper_precision" in delta
    assert "paper_success" in delta
    assert "delta_precision" in delta
    assert "delta_success" in delta


def test_all_supported_datasets_have_paper_metrics():
    for name in SUPPORTED_DATASETS:
        assert name in PAPER_METRICS
        assert PAPER_METRICS[name]["precision"] > 0.0
        assert PAPER_METRICS[name]["success"] > 0.0


def test_load_sequences_missing_root_returns_empty():
    missing = Path("/tmp/definitely-not-a-real-lurcher-dataset-root")
    if missing.exists():
        pytest.skip("unexpected collision with test path")
    ds = load_sequences("UAVDT", missing)
    assert isinstance(ds, UAVEvalDataset)
    assert len(ds) == 0


def test_load_sequences_reads_gt(tmp_path: Path):
    seq_dir = tmp_path / "uav0001"
    seq_dir.mkdir()
    (seq_dir / "groundtruth.txt").write_text("10,10,20,20\n12,14,20,20\n14,18,20,20\n")
    dataset = load_sequences("UAVDT", tmp_path, limit=1)
    assert len(dataset) == 1
    seq = next(iter(dataset))
    assert seq.name == "uav0001"
    assert len(seq.frames) == 3
    assert seq.frames[0].gt_box.x == 10.0


def test_report_writer_creates_file(tmp_path: Path):
    dataset = iter_synthetic_sequences(dataset="UAVDT", num_sequences=1, frames_per_sequence=4)
    result = evaluate_dataset(dataset, identity_tracker)
    report_path = tmp_path / "reports" / "repro.md"
    written = write_report([result], report_path)
    assert written.exists()
    text = written.read_text(encoding="utf-8")
    assert "UAVDT" in text
    assert "Paper" in text


def test_sequence_result_requires_nonempty(tmp_path: Path):
    empty_seq = Sequence(name="empty", dataset="UAVDT", frames=())
    empty_ds = UAVEvalDataset(name="UAVDT", root=None, sequences=(empty_seq,))
    result = evaluate_dataset(empty_ds, identity_tracker)
    assert result.num_sequences == 0
    assert result.num_frames == 0


def test_sequence_frame_index_is_contiguous():
    dataset = iter_synthetic_sequences(dataset="UAVDT", num_sequences=1, frames_per_sequence=6)
    seq = next(iter(dataset))
    indices = [f.index for f in seq.frames]
    assert indices == list(range(6))
    assert all(isinstance(f, SequenceFrame) for f in seq.frames)
