# LURCHER — Design & Implementation TODO

Paper: Layer-Guided UAV Tracking (LGTrack)
ArXiv: https://arxiv.org/abs/2602.13636
Defense Score: 40/50 | Tier: T3

## Paper Verification
- [x] Read paper fully
- [x] Clone reference repo: https://github.com/XiaoMoc/LGTrack
- [x] Attempt reference smoke run (env dependency gaps documented)
- [x] Identify gaps vs our hardware/toolchain
- [x] Document take / skip / adapt
- [x] Verdict: VERIFIED-WITH-RISKS (not killed)

## Documentation / Planning
- [x] Create `ASSETS.md`
- [x] Create full PRD suite (`prds/PRD-01..07.md`)
- [x] Create task suite (`tasks/INDEX.md` + task files)
- [x] Upgrade top-level `PRD.md` to full implementation PRD

## Architecture Design
- [x] Define input/output interfaces
- [x] Map dependencies to wave modules (YOLO26 optional dependency)
- [x] Choose backbone model plan (DeiT-tiny baseline)
- [x] Define config schema in `configs/default.toml`
- [ ] Add architecture diagram artifact

## Phase 1 — Scaffold (Initial)
- [x] `pyproject.toml` dependencies and scripts
- [x] `src/anima_lurcher/` package structure
- [x] Config loading (TOML -> typed dataclasses)
- [x] Device backend abstraction (`mlx|cuda|cpu|auto`)
- [x] Initial LGTrack scaffold (SGLA + GGCA + ORR hooks)
- [x] Inference and dry-run training CLIs
- [x] Unit tests (5 passing)
- [ ] Docker setup verification for serve profile

## Phase 2 — Paper Reproduction
- [ ] Implement real dataset loaders for DTB70/UAVDT/UAV123
- [ ] Implement evaluation metrics and runner
- [ ] Run benchmark reproduction on GPU
- [ ] Compare metrics to paper and document deltas

## Phase 3 — Hardware Adaptation
- [ ] Validate MLX execution path on Mac Studio
- [ ] Validate CUDA execution path on Vast.ai GPU
- [ ] Run backend parity checks with required tolerances
- [ ] Integrate YOLO26 fine-tuned detector path (if required by pipeline)

## Phase 4 — Integration
- [ ] FastAPI serving endpoints
- [ ] Docker serve pipeline
- [ ] ROS2 node + launch integration
- [ ] Simulator bridge integration notes
- [ ] Production export/report/checklist artifacts

## Open Risks
- [ ] Confirm UAVDT dataset acquisition path and licensing details
- [ ] Resolve upstream repo license ambiguity
- [ ] Address low external reproduction evidence with internal benchmark evidence
