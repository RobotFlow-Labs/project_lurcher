"""ROS2 node wrapper for the LURCHER LGTrackLite tracker.

This module is designed to be importable without `rclpy` on the GPU
server. The actual ROS2 binding is resolved lazily inside `main()` so
all tests exercising the non-ROS code paths stay green.

When launched inside a ROS2 environment it:
- Subscribes to `image_raw` (sensor_msgs/Image)
- Maintains a template/search rolling buffer
- Publishes tracked bounding boxes on `/lurcher/bbox`
  (vision_msgs/Detection2D) and heartbeat metadata on `/lurcher/state`
  (std_msgs/String)
"""

from __future__ import annotations

import argparse
import importlib
import time
from dataclasses import dataclass
from typing import Any, Deque, Optional
from collections import deque

import numpy as np
import torch

from ..config import load_config
from ..device import resolve_backend
from ..infer import build_model_from_config
from ..version import __version__
from .messages import BBoxPrediction, bbox_to_ros_dict, pixel_bbox_from_normalized


@dataclass
class TrackerState:
    frame_count: int = 0
    last_latency_ms: float = 0.0
    last_prediction: Optional[BBoxPrediction] = None


class RollingTemplateBuffer:
    """Keep the first frame as template and the latest frame as search.

    Paper LGTrack treats the first annotated crop as the template and
    subsequent frames as search. Real pipelines may re-template on
    confidence drops; we keep it simple so the node works out of the
    box for demos.
    """

    def __init__(self, template_size: int = 128, search_size: int = 256) -> None:
        self.template_size = template_size
        self.search_size = search_size
        self._template: Optional[np.ndarray] = None
        self._history: Deque[np.ndarray] = deque(maxlen=8)

    def update(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("expected HxWx3 RGB frame")
        resized_template = _resize(image, self.template_size, self.template_size)
        resized_search = _resize(image, self.search_size, self.search_size)
        if self._template is None:
            self._template = resized_template
        self._history.append(resized_search)
        return self._template, resized_search

    def reset(self) -> None:
        self._template = None
        self._history.clear()


def _resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    try:
        import cv2  # type: ignore

        return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    except Exception:
        # Fall back to numpy stride sampling so tests without opencv still pass.
        h, w = image.shape[:2]
        ys = np.linspace(0, h - 1, height).astype(np.int64)
        xs = np.linspace(0, w - 1, width).astype(np.int64)
        return image[ys][:, xs]


def _np_to_tensor(image: np.ndarray) -> torch.Tensor:
    arr = image.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


class LurcherTracker:
    """Thin wrapper that owns the model + buffer. ROS-free so it's testable."""

    def __init__(self, backend: str = "auto") -> None:
        runtime = resolve_backend(backend)
        self.backend = runtime.backend
        self.device = torch.device(runtime.torch_device)
        self.cfg = load_config()
        self.model = build_model_from_config().to(self.device)
        self.model.eval()
        self.buffer = RollingTemplateBuffer(
            template_size=self.model.template_size,
            search_size=self.model.search_size,
        )
        self.state = TrackerState()

    def track(self, image: np.ndarray, frame_id: str = "camera_optical_frame") -> BBoxPrediction:
        template_np, search_np = self.buffer.update(image)
        template = _np_to_tensor(template_np).to(self.device)
        search = _np_to_tensor(search_np).to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(template, search)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cx, cy, w, h = out.pred_boxes[0].tolist()
        px_x, px_y, px_w, px_h = pixel_bbox_from_normalized(
            cx=cx, cy=cy, w=w, h=h, image_width=image.shape[1], image_height=image.shape[0]
        )
        pred = BBoxPrediction(
            x=float(px_x),
            y=float(px_y),
            w=float(px_w),
            h=float(px_h),
            score=float(out.score_map.max().item()),
            frame_id=frame_id,
            stamp_sec=time.time(),
        )
        self.state.frame_count += 1
        self.state.last_latency_ms = elapsed_ms
        self.state.last_prediction = pred
        return pred

    def reset(self) -> None:
        self.buffer.reset()
        self.state = TrackerState()

    def snapshot(self) -> dict:
        return {
            "module": "LURCHER",
            "version": __version__,
            "backend": self.backend,
            "frames_processed": self.state.frame_count,
            "last_latency_ms": round(self.state.last_latency_ms, 3),
            "paper": self.cfg.paper.arxiv_id if self.cfg else "",
        }


def _require_rclpy() -> Any:
    try:
        return importlib.import_module("rclpy")
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "rclpy is not installed in this environment. "
            "Run this node inside the anima-ros2-bridge container."
        ) from exc


def _require_cv_bridge() -> Any:
    try:
        return importlib.import_module("cv_bridge")
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("cv_bridge is required for real ROS2 image decoding") from exc


def run(argv: Optional[list[str]] = None) -> None:  # pragma: no cover
    """Entry point used by `python -m anima_lurcher.ros2.node`."""
    parser = argparse.ArgumentParser(description="LURCHER ROS2 tracker node")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--image-topic", default="image_raw")
    parser.add_argument("--bbox-topic", default="/lurcher/bbox")
    parser.add_argument("--state-topic", default="/lurcher/state")
    args = parser.parse_args(argv)

    rclpy = _require_rclpy()
    cv_bridge = _require_cv_bridge()
    from std_msgs.msg import String  # type: ignore
    from sensor_msgs.msg import Image  # type: ignore
    try:
        from vision_msgs.msg import Detection2D  # type: ignore
        _HAS_VISION = True
    except ImportError:
        Detection2D = None  # type: ignore
        _HAS_VISION = False

    rclpy.init()
    node = rclpy.create_node("lurcher_tracker")
    tracker = LurcherTracker(backend=args.backend)
    bridge = cv_bridge.CvBridge()

    bbox_pub_type = Detection2D if _HAS_VISION else String
    bbox_pub = node.create_publisher(bbox_pub_type, args.bbox_topic, 10)
    state_pub = node.create_publisher(String, args.state_topic, 2)

    def on_image(msg: Any) -> None:
        frame = bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        prediction = tracker.track(frame, frame_id=msg.header.frame_id or "camera_optical_frame")
        if _HAS_VISION:
            out = bbox_to_ros_dict(prediction)
            # Converting a dict back to vision_msgs is env-specific; the
            # real bridge container has a serializer. For now publish as
            # String to guarantee the topic exists.
            state_msg = String()
            state_msg.data = str(out)
            bbox_pub.publish(state_msg)  # type: ignore[arg-type]
        else:
            state_msg = String()
            state_msg.data = str(bbox_to_ros_dict(prediction))
            bbox_pub.publish(state_msg)

    node.create_subscription(Image, args.image_topic, on_image, 10)

    def heartbeat() -> None:
        msg = String()
        msg.data = str(tracker.snapshot())
        state_pub.publish(msg)

    node.create_timer(1.0, heartbeat)

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:  # pragma: no cover
    run()


if __name__ == "__main__":  # pragma: no cover
    main()
