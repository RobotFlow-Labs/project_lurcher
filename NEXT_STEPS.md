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
- [x] PRD-04 code: dataset adapters + benchmark runner + smoke report
- [x] PRD-05 code: FastAPI serving layer + Docker serve profile
- [x] PRD-06 code: ROS2 node + messages + launch file (lazy rclpy)
- [x] PRD-07 code: production hardening + export pipeline + reports
- [x] Hero image (1280x640 Industrial Cyberpunk) + anima_module.yaml
- [x] Unit tests passing (`pytest -q` => 56 passed as of 2026-04-11)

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
| 2026-04-11 | LURCHER agent | PRD-05 complete: FastAPI app with lazy model holder, /health /ready /info /metrics /predict /predict/b64, Dockerfile.serve (CPU-first), docker-compose.serve.yml (cpu + gpu profile), 10 smoke tests. 33/33 green. | PRD-06 ROS2 |
| 2026-04-11 | LURCHER agent | PRD-06 complete: ros2/messages.py (bbox conversion), ros2/node.py (LurcherTracker ROS-free wrapper + rolling template buffer + lazy rclpy/cv_bridge), launch file with offline fallback, 11 smoke tests. 44/44 green. | PRD-07 production |
| 2026-04-11 | LURCHER agent | PRD-07 complete: production.py (FallbackBackend, HealthTracker p50/p95, config_hash, self-check CLI), scripts/export_model.sh (pth→safetensors→onnx→TRT), TRAINING_REPORT.md template, PRODUCTION_CHECKLIST.md, 12 tests. 56/56 green. Self-check ok=true on CPU in 105 ms. | Hero image + anima_module.yaml + push |
| 2026-04-11 | LURCHER agent | Hero created via /anima-create-hero (1280x640 Industrial Cyberpunk, screenshotted with google-chrome headless), README updated with hero + module status, anima_module.yaml registry manifest committed. Training intentionally deferred — GPUs 2-7 reserved for NIGHTHAWK HiRes mega build. | Push to GitHub + save memory |
| 2026-04-11 | LURCHER agent | Polish sweep (5 small commits): ruff lint fixes, thread-safe HealthTracker + linear percentiles, hardened /predict + fastapi TestClient coverage, seeded reproducibility helper plumbed into eval CLI, hero PNG regenerated + README refresh. Tests 56 → 75 green. /code-review next. | Run /code-review, push, save memory |
