# LURCHER — Execution Ledger

Resume rule: Read this file completely before writing code.
This project covers exactly one paper: Layer-Guided UAV Tracking (LGTrack).

## 1. Working Rules
- Work only inside `project_lurcher/`.
- Prefix every commit with `[LURCHER]`.
- Stage only files from this project.
- Shared datasets are read-only.
- Verify paper/reproducibility before large implementation work.

## 2. Paper
- Title: Layer-Guided UAV Tracking: Enhancing Efficiency and Occlusion Robustness
- ArXiv: https://arxiv.org/abs/2602.13636
- Repo: https://github.com/XiaoMoc/LGTrack
- Compute class: GPU-NEED
- Defense Score / Tier: 40/50 (T3)
- Verification status: VERIFIED-WITH-RISKS

## 3. Verification Outcome (2026-04-10)

### Confirmed
- [x] Paper PDF read completely (`papers/2602.13636.pdf`)
- [x] Reference repo cloned (`repositories/LGTrack`, commit `c18257e`)
- [x] Reported architecture and training recipe extracted and mapped
- [x] Reported metrics captured (UAVDT 82.8 Prec, 60.4 Succ, 258.7 FPS)
- [x] Dataset requirements enumerated
- [x] Shared volume preflight script implemented (`scripts/download_data.sh`)

### Red Flags (CTO review required)
- Very early citation/reproduction evidence.
- Upstream repo has no explicit license file.
- UAVDT public endpoint reliability was inconsistent.
- Upstream stack (PyTorch/CUDA) is older than current wave infra.

### Verdict
Proceed with implementation (do not kill project), keep risks visible in reporting.

## 4. Datasets
Primary mount:
- `/Volumes/AIFlowDev/RobotFlowLabs/datasets/`

Current observations:
- VisDrone staging path found.
- UAVDT / DroneVehicle / SeaDronesSee not fully validated in local shared tree.
- Internal 1.8M dataset path still needs exact manifest mapping.

Preflight command:
- `bash scripts/download_data.sh`

## 5. Current Build State
Completed:
- [x] Full PRD suite generated (`prds/PRD-01..07.md` + `prds/README.md`)
- [x] Task suite generated (`tasks/INDEX.md` + PRD task files)
- [x] Asset manifest generated (`ASSETS.md`)
- [x] Initial model scaffold implemented (SGLA + GGCA + ORR)
- [x] Inference/train dry-run entrypoints implemented
- [x] YOLO26 lazy integration hook added
- [x] Unit tests passing (`pytest -q` => 23 passed as of 2026-04-11)
- [x] PRD-04 code: dataset adapters + benchmark runner + smoke report

Pending next:
- [ ] Wire real DTB70/UAVDT/UAV123 sequences once datasets mounted
- [ ] Add API serving layer and Docker serve profile (PRD-05)
- [ ] Add ROS2 node + launch integration (PRD-06)
- [ ] Add production hardening/export/report templates (PRD-07)
- [ ] Execute full CUDA and MLX parity runs with tolerances
- [ ] Train LGTrackLite once NIGHTHAWK mega build frees GPUs 2-7

## 6. Active Execution Backlog
- [x] Read paper completely
- [x] Check reference repo (clone, deps, test run feasibility)
- [x] Verify reported metrics are plausible
- [x] Check for independent reproductions
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [x] Write `download_data.sh`
- [x] Design module architecture (update PRD docs)
- [x] Implement Phase 1 scaffold + synthetic tests
- [ ] Implement Phase 2 reproduction on reference datasets
- [ ] Implement Phase 3 hardware adaptation (MLX + CUDA)
- [ ] Implement Phase 4 integration (ROS2 + simulator + docker serve)

## 7. Session Log
| Date | Agent | What happened | Next |
|---|---|---|---|
| 2026-04-10 | LURCHER agent | Ran initial `/anima-autopilot`: verified paper/repo/datasets, created `ASSETS.md`, full `prds/`, full `tasks/`, implemented LGTrackLite scaffold + tests | Start PRD-04 evaluation pipeline and dataset adapters |
| 2026-04-11 | LURCHER agent | PRD-04 complete: `data/uav_eval.py` (DTB70/UAVDT/UAV123 adapters), `eval.py` (Precision/Success/FPS runner + paper delta report), 18 new metric tests, smoke report at `reports/repro-2602.13636.md`. 23/23 tests green. | PRD-05 API + Docker serve |
