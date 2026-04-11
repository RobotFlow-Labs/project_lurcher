"""ROS2 message conversion helpers for LURCHER.

These helpers are intentionally pure-Python so they can be unit tested
on the GPU server (no rclpy available there). They handle:

- Converting between normalized `[cx, cy, w, h]` boxes produced by
  LGTrackLite and pixel `[x, y, w, h]` boxes expected by downstream
  ROS2 nodes.
- Packaging a prediction into a dict that mirrors the
  `vision_msgs/Detection2D` schema for the actual node wrapper.
- Providing a stub image decoder used by tests when cv_bridge is not
  installed.

The production node (`node.py`) swaps the stub decoder for real
cv_bridge at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class BBoxPrediction:
    """A single-object tracking prediction."""

    x: float
    y: float
    w: float
    h: float
    score: float
    frame_id: str = "camera_optical_frame"
    stamp_sec: float = 0.0

    def as_xywh(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)


def normalize_bbox(
    pixel_xywh: Sequence[float], image_width: int, image_height: int
) -> Tuple[float, float, float, float]:
    """Convert a pixel `[x, y, w, h]` box to normalized `[cx, cy, w, h]`."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive")
    x, y, w, h = pixel_xywh
    cx = (x + w / 2.0) / image_width
    cy = (y + h / 2.0) / image_height
    nw = w / image_width
    nh = h / image_height
    return (cx, cy, nw, nh)


def pixel_bbox_from_normalized(
    cx: float, cy: float, w: float, h: float, image_width: int, image_height: int
) -> Tuple[float, float, float, float]:
    """Convert normalized `[cx, cy, w, h]` to pixel `[x, y, w, h]`."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive")
    px_w = max(0.0, min(1.0, w)) * image_width
    px_h = max(0.0, min(1.0, h)) * image_height
    px_x = max(0.0, min(1.0, cx)) * image_width - px_w / 2.0
    px_y = max(0.0, min(1.0, cy)) * image_height - px_h / 2.0
    return (px_x, px_y, px_w, px_h)


def bbox_to_ros_dict(pred: BBoxPrediction) -> dict:
    """Serialize a prediction into a vision_msgs-compatible dict."""
    return {
        "header": {
            "stamp": {"sec": int(pred.stamp_sec)},
            "frame_id": pred.frame_id,
        },
        "bbox": {
            "center": {"position": {"x": pred.x + pred.w / 2.0, "y": pred.y + pred.h / 2.0, "theta": 0.0}},
            "size_x": pred.w,
            "size_y": pred.h,
        },
        "results": [{"hypothesis": {"class_id": "uav", "score": float(pred.score)}}],
    }


def batch_bboxes_to_ros(preds: Iterable[BBoxPrediction]) -> List[dict]:
    return [bbox_to_ros_dict(p) for p in preds]


def decode_image_msg_stub(raw_bytes: bytes, height: int, width: int) -> np.ndarray:
    """Stub image decoder used by tests when cv_bridge isn't available.

    Treats the buffer as raw RGB888 and pads/clips as needed so unit
    tests don't have to build synthetic ROS messages.
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    expected = height * width * 3
    buf = raw_bytes
    if len(buf) < expected:
        buf = buf + bytes(expected - len(buf))
    elif len(buf) > expected:
        buf = buf[:expected]
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    return arr


def interpolate_centers(
    a: BBoxPrediction, b: BBoxPrediction, alpha: float
) -> Tuple[float, float]:
    """Linearly interpolate the center of two predictions (used by smoothing)."""
    alpha = max(0.0, min(1.0, alpha))
    ax = a.x + a.w / 2.0
    ay = a.y + a.h / 2.0
    bx = b.x + b.w / 2.0
    by = b.y + b.h / 2.0
    return (ax * (1 - alpha) + bx * alpha, ay * (1 - alpha) + by * alpha)
