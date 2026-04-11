"""Smoke tests for the LURCHER ROS2 node and message helpers.

rclpy is not installed on the GPU server so we only test the pure-Python
paths: conversion helpers, the rolling template buffer, and the
LurcherTracker wrapper (which runs on CPU without ROS).
"""

from __future__ import annotations

import numpy as np
import pytest

from anima_lurcher.ros2 import (
    BBoxPrediction,
    bbox_to_ros_dict,
    decode_image_msg_stub,
    normalize_bbox,
    pixel_bbox_from_normalized,
)
from anima_lurcher.ros2.messages import batch_bboxes_to_ros, interpolate_centers
from anima_lurcher.ros2.node import LurcherTracker, RollingTemplateBuffer


def test_normalize_bbox_roundtrip():
    pixel = (100.0, 200.0, 50.0, 80.0)
    cx, cy, w, h = normalize_bbox(pixel, image_width=640, image_height=480)
    restored = pixel_bbox_from_normalized(cx, cy, w, h, image_width=640, image_height=480)
    assert restored[2] == pytest.approx(50.0, rel=1e-6)
    assert restored[3] == pytest.approx(80.0, rel=1e-6)
    assert restored[0] == pytest.approx(100.0, rel=1e-6)
    assert restored[1] == pytest.approx(200.0, rel=1e-6)


def test_normalize_bbox_rejects_zero_size():
    with pytest.raises(ValueError):
        normalize_bbox((0, 0, 1, 1), image_width=0, image_height=100)


def test_bbox_to_ros_dict_has_expected_keys():
    pred = BBoxPrediction(x=10.0, y=20.0, w=30.0, h=40.0, score=0.9, frame_id="cam", stamp_sec=1.0)
    payload = bbox_to_ros_dict(pred)
    assert "header" in payload
    assert "bbox" in payload
    assert "results" in payload
    assert payload["results"][0]["hypothesis"]["class_id"] == "uav"
    assert payload["bbox"]["size_x"] == 30.0
    assert payload["bbox"]["center"]["position"]["x"] == 25.0


def test_batch_bboxes_to_ros():
    preds = [
        BBoxPrediction(x=0, y=0, w=1, h=1, score=0.1),
        BBoxPrediction(x=5, y=5, w=1, h=1, score=0.2),
    ]
    out = batch_bboxes_to_ros(preds)
    assert len(out) == 2
    assert out[0]["results"][0]["hypothesis"]["score"] == pytest.approx(0.1)


def test_decode_image_stub_produces_correct_shape():
    raw = b"\x00" * (32 * 32 * 3)
    arr = decode_image_msg_stub(raw, height=32, width=32)
    assert arr.shape == (32, 32, 3)
    assert arr.dtype == np.uint8


def test_decode_image_stub_pads_short_buffer():
    arr = decode_image_msg_stub(b"\x01\x02\x03", height=4, width=4)
    assert arr.shape == (4, 4, 3)


def test_interpolate_centers_midpoint():
    a = BBoxPrediction(x=0, y=0, w=10, h=10, score=1.0)
    b = BBoxPrediction(x=10, y=10, w=10, h=10, score=1.0)
    cx, cy = interpolate_centers(a, b, alpha=0.5)
    assert cx == pytest.approx(10.0)
    assert cy == pytest.approx(10.0)


def test_rolling_buffer_retains_first_template():
    buf = RollingTemplateBuffer(template_size=32, search_size=64)
    frame_a = np.full((100, 100, 3), 10, dtype=np.uint8)
    frame_b = np.full((100, 100, 3), 200, dtype=np.uint8)
    t1, s1 = buf.update(frame_a)
    t2, s2 = buf.update(frame_b)
    assert t1.shape == (32, 32, 3)
    assert s1.shape == (64, 64, 3)
    assert np.array_equal(t1, t2), "Template should not change after first frame"
    assert not np.array_equal(s1, s2)


def test_rolling_buffer_rejects_wrong_shape():
    buf = RollingTemplateBuffer()
    with pytest.raises(ValueError):
        buf.update(np.zeros((10, 10), dtype=np.uint8))


def test_lurcher_tracker_runs_cpu_smoke():
    tracker = LurcherTracker(backend="cpu")
    frame = np.random.randint(0, 255, size=(240, 320, 3), dtype=np.uint8)
    pred = tracker.track(frame, frame_id="cam")
    assert isinstance(pred, BBoxPrediction)
    assert pred.frame_id == "cam"
    assert 0.0 <= pred.x <= 320.0 + 1e-3
    assert 0.0 <= pred.y <= 240.0 + 1e-3
    snap = tracker.snapshot()
    assert snap["frames_processed"] == 1
    assert snap["backend"] == "cpu"


def test_lurcher_tracker_reset_clears_state():
    tracker = LurcherTracker(backend="cpu")
    frame = np.random.randint(0, 255, size=(128, 128, 3), dtype=np.uint8)
    tracker.track(frame)
    tracker.reset()
    snap = tracker.snapshot()
    assert snap["frames_processed"] == 0
