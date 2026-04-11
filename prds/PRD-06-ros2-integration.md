# PRD-06: ROS2 Integration

> Module: LURCHER | Priority: P1
> Depends on: PRD-05
> Status: ✅ Code-ready (rclpy/cv_bridge loaded lazily inside container)

## Objective
Integrate LURCHER tracker into ANIMA ROS2 graph with publish/subscribe interfaces for UAV defense pipelines.

## Context (from paper)
LGTrack targets UAV tracking in dynamic scenes; ROS2 integration is required to consume sensor streams and emit tracking outputs for downstream behavior modules.

## Acceptance Criteria
- [ ] ROS2 node wraps tracker inference loop.
- [ ] Node subscribes image stream and publishes tracked bounding boxes.
- [ ] Launch file starts node with configurable backend/model config.
- [ ] Bridge compatibility documented for `anima-ros2-bridge`.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_lurcher/ros2/node.py` | ROS2 node wrapper | UAV tracking runtime | 180 |
| `src/anima_lurcher/ros2/messages.py` | conversion helpers | integration | 80 |
| `ros2/launch/lurcher.launch.py` | launch file | integration | 40 |
| `tests/test_ros2_node_smoke.py` | smoke test with stubs | — | 90 |

## Architecture Detail (from paper)
### Inputs
- ROS image topic(s), optional external detections.

### Outputs
- ROS tracking topic with bbox + confidence + timestamp.

### Algorithm
```python
def callback(image_msg):
    template, search = temporal_builder.update(image_msg)
    out = tracker(template, search)
    publish_bbox(out.pred_boxes)
```

## Dependencies
```toml
rclpy = "system"
cv_bridge = "system"
```

## Data Requirements
| Asset | Size | Path | Download |
|---|---:|---|---|
| ROS bags (UAV scenarios) | TBD | shared datasets/rosbags | internal |

## Test Plan
```bash
pytest -q tests/test_ros2_node_smoke.py
python ros2/launch/lurcher.launch.py --backend cpu
```

## References
- Depends on: PRD-05
- Feeds into: PRD-07
