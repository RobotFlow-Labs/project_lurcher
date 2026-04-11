"""Launch file for the LURCHER ROS2 tracker node.

Usage (inside anima-ros2-bridge container):

    ros2 launch ros2/launch/lurcher.launch.py backend:=cuda image_topic:=/camera/image_raw

The launch file falls back to a plain Python entry point if `launch_ros`
is not installed, which keeps the file usable for offline tests.
"""

from __future__ import annotations

import os
import sys


def _try_ros_launch():
    try:
        from launch import LaunchDescription  # type: ignore
        from launch.actions import DeclareLaunchArgument  # type: ignore
        from launch.substitutions import LaunchConfiguration  # type: ignore
        from launch_ros.actions import Node  # type: ignore
    except ImportError:
        return None

    def generate_launch_description():
        backend = LaunchConfiguration("backend")
        image_topic = LaunchConfiguration("image_topic")
        bbox_topic = LaunchConfiguration("bbox_topic")
        state_topic = LaunchConfiguration("state_topic")

        return LaunchDescription(
            [
                DeclareLaunchArgument("backend", default_value="auto"),
                DeclareLaunchArgument("image_topic", default_value="image_raw"),
                DeclareLaunchArgument("bbox_topic", default_value="/lurcher/bbox"),
                DeclareLaunchArgument("state_topic", default_value="/lurcher/state"),
                Node(
                    package="anima_lurcher",
                    executable="anima_lurcher.ros2.node",
                    name="lurcher_tracker",
                    output="screen",
                    parameters=[
                        {"backend": backend},
                        {"image_topic": image_topic},
                        {"bbox_topic": bbox_topic},
                        {"state_topic": state_topic},
                    ],
                ),
            ]
        )

    return generate_launch_description


generate_launch_description = _try_ros_launch()


def _offline_main() -> int:
    print("[lurcher.launch] launch_ros not found — running offline node directly.")
    from anima_lurcher.ros2 import node as lurcher_node

    argv = []
    for key in ("backend", "image_topic", "bbox_topic", "state_topic"):
        value = os.environ.get(f"LURCHER_{key.upper()}")
        if value is not None:
            argv.extend([f"--{key.replace('_', '-')}", value])
    try:
        lurcher_node.run(argv)
    except RuntimeError as exc:
        print(f"[lurcher.launch] cannot run offline: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    if generate_launch_description is None:
        sys.exit(_offline_main())
    # When executed directly under ros2 launch, it will pick up the factory.
