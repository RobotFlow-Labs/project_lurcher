"""ROS2 integration for LURCHER.

This subpackage is importable even when rclpy is not installed on the host
(the GPU server does not ship ROS2 inside the `forge-data` Python env). The
heavy rclpy bindings are loaded lazily inside `node.py`'s `main()`. Plain
conversion helpers in `messages.py` work without ROS2 and are covered by
the smoke tests.
"""

from .messages import (
    BBoxPrediction,
    bbox_to_ros_dict,
    decode_image_msg_stub,
    normalize_bbox,
    pixel_bbox_from_normalized,
)

__all__ = [
    "BBoxPrediction",
    "bbox_to_ros_dict",
    "decode_image_msg_stub",
    "normalize_bbox",
    "pixel_bbox_from_normalized",
]
