# LURCHER PRD Index

Build order follows dependency flow from foundation to production.

| PRD | Title | Priority | Depends On | Status |
|---|---|---|---|---|
| PRD-01 | Foundation & Config | P0 | None | ⬜ Not started |
| PRD-02 | Core Model (LGTrack) | P0 | PRD-01 | ⬜ Not started |
| PRD-03 | Inference Pipeline | P0 | PRD-02 | ⬜ Not started |
| PRD-04 | Evaluation & Reproduction | P1 | PRD-03 | ⬜ Not started |
| PRD-05 | API & Docker Serving | P1 | PRD-03 | ⬜ Not started |
| PRD-06 | ROS2 Integration | P1 | PRD-05 | ⬜ Not started |
| PRD-07 | Production Hardening | P2 | PRD-04, PRD-06 | ⬜ Not started |

## Implementation Notes
- Paper anchors: §3.2 (GGCA), §3.3 (SGLA), §3.4 (ORR), §4.1 (training recipe).
- YOLO26 default is required for detector side adaptation.
- Dual backend (`mlx|cuda|cpu`) is mandatory across executable entrypoints.
