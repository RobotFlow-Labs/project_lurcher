# LURCHER Task Index — 21 Tasks

## Build Order

| Task | Title | Depends | Status |
|---|---|---|---|
| PRD-0101 | Define config schema and defaults | None | ⬜ |
| PRD-0102 | Implement backend resolver and CLI flag plumbing | PRD-0101 | ⬜ |
| PRD-0103 | Add dataset preflight + foundation tests | PRD-0102 | ⬜ |
| PRD-0201 | Implement SGLA selector and label generation | PRD-0102 | ⬜ |
| PRD-0202 | Implement GGCA grouped attention module | PRD-0201 | ⬜ |
| PRD-0203 | Implement ORR + assemble LGTrackLite | PRD-0202 | ⬜ |
| PRD-0301 | Build config-driven inference constructor | PRD-0203 | ⬜ |
| PRD-0302 | Add YOLO26 lazy integration hook | PRD-0301 | ⬜ |
| PRD-0303 | Add inference CLI smoke + tests | PRD-0302 | ⬜ |
| PRD-0401 | Create UAV benchmark dataset adapters | PRD-0303 | ⬜ |
| PRD-0402 | Implement precision/success/FPS metrics | PRD-0401 | ⬜ |
| PRD-0403 | Build evaluation runner + reproducibility report | PRD-0402 | ⬜ |
| PRD-0501 | Implement FastAPI serving endpoints | PRD-0303 | ⬜ |
| PRD-0502 | Add Docker serving profile and env wiring | PRD-0501 | ⬜ |
| PRD-0503 | Add API smoke and latency checks | PRD-0502 | ⬜ |
| PRD-0601 | Implement ROS2 tracker node skeleton | PRD-0503 | ⬜ |
| PRD-0602 | Add ROS2 adapters and launch file | PRD-0601 | ⬜ |
| PRD-0603 | Add ROS2 smoke tests and bridge docs | PRD-0602 | ⬜ |
| PRD-0701 | Add reliability guards and telemetry | PRD-0403, PRD-0603 | ⬜ |
| PRD-0702 | Add export pipeline script | PRD-0701 | ⬜ |
| PRD-0703 | Finalize production checklist and training report | PRD-0702 | ⬜ |

## Parallelization Guidance
- PRD-040x and PRD-050x can run in parallel after PRD-0303.
- PRD-060x starts after PRD-0503.
- PRD-070x starts once PRD-0403 and PRD-0603 are complete.
