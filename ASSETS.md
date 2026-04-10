# LURCHER — Asset Manifest

## Paper
- Title: Layer-Guided UAV Tracking: Enhancing Efficiency and Occlusion Robustness
- ArXiv: 2602.13636 ([abs](https://arxiv.org/abs/2602.13636), [pdf](https://arxiv.org/pdf/2602.13636.pdf))
- Reference repo: https://github.com/XiaoMoc/LGTrack
- Local paper file: `papers/2602.13636.pdf`
- Local extracted text: `papers/2602.13636.extracted.txt`

## Status: ALMOST

This module is paper-verified and scaffolded, but not yet benchmark-reproduced on full datasets/GPU.

## Verification Snapshot (2026-04-10)
- Paper read end-to-end: DONE
- Reference repo cloned: DONE (`repositories/LGTrack`, commit `c18257e`)
- Reference repo smoke execution: PARTIAL (code imports require full training env)
- Datasets availability (shared volume): PARTIAL
- Independent reproduction/citations: LOW EVIDENCE (very early paper)

## Red Flags (CTO Review Queue)
- Very early paper lifecycle (current citation count is minimal).
- Upstream repo has low community activity and no explicit license file.
- `uavdt.github.io` accessibility was unstable during verification (public URL reliability risk).
- Upstream environment is pinned to older toolchain (PyTorch 1.12/CUDA 10.2), requiring modernization for current CUDA/MLX.

## Pretrained Weights
| Model | Size | Source | Intended Path | Status |
|---|---:|---|---|---|
| DeiT-tiny backbone (ViT-12) | ~5-6M params | timm/DeiT ecosystem | `/Volumes/AIFlowDev/RobotFlowLabs/models/deit_tiny/` | MISSING |
| LGTrack official checkpoint (if released) | TBD | XiaoMoc/LGTrack | `/Volumes/AIFlowDev/RobotFlowLabs/models/lgtrack/` | MISSING |
| YOLO26 base (`yolo26m.pt`) | TBD | internal wave baseline / Ultralytics-compatible registry | `/Volumes/AIFlowDev/RobotFlowLabs/models/yolo26/` | MISSING |
| YOLO26 UAV fine-tune (`yolo26m-uav-1p8m.pt`) | TBD | Wave-10 sibling output | `/Volumes/AIFlowDev/RobotFlowLabs/models/yolo26/` | DEPENDENCY |

## Datasets
| Dataset | Size (approx) | Split/Use | Source | Path | Status |
|---|---:|---|---|---|---|
| 1.8M Mega UAV (internal) | 1.8M images | Train/finetune | Internal | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/` | PARTIAL (not yet enumerated) |
| VisDrone | ~10K images (tracking/detection variants) | Eval + adaptation | https://github.com/VisDrone/VisDrone-Dataset | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/wave10_staging/visdrone` | FOUND |
| UAVDT | ~80K frames | Primary benchmark | https://uavdt.github.io/ | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/` | MISSING/UNVERIFIED |
| DroneVehicle | multi-modal UAV vehicle | Domain adaptation | public dataset site | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/` | UNVERIFIED |
| SeaDronesSee | maritime UAV | Domain stress test | https://seadronessee.cs.uni-tuebingen.de/ | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/` | UNVERIFIED |

## Hyperparameters (from paper)
| Param | Value | Paper Section |
|---|---|---|
| Backbone | DeiT-tiny ViT, 12 Transformer blocks | §4.1(1) |
| Saturation layer `l*` | 8 | §4.1(1), §4.3.1 |
| Template/Search input | 128x128 / 256x256 | §4.1(1) |
| SGLA selector | 3-layer MLP, hidden dim 160 | §3.3, §4.1(1) |
| Training epochs | 120 | §4.1(2) |
| Matching pairs per epoch | 60k | §4.1(2) |
| Optimizer | AdamW | §4.1(2) |
| LR head | 4e-4 | §4.1(2) |
| LR backbone + selector | 4e-5 | §4.1(2) |
| LR schedule | x0.1 at epoch 80 | §4.1(2) |
| Datasets used in training | LaSOT, COCO, TrackingNet, GOT-10k | §4, §4.1(2) |
| Inference prior | Hamming/Hanning window penalty | §4.1(3) |

## Expected Metrics (from paper)
| Benchmark | Metric | Paper Value | Our Target |
|---|---|---:|---:|
| UAVDT | Precision | 82.8 | >= 80.0 (phase-2 gate), >= 82.0 (phase-3 gate) |
| UAVDT | Success | 60.4 | >= 58.0 (phase-2 gate), >= 60.0 (phase-3 gate) |
| UAV123 | Precision | 84.3 | >= 82.0 |
| UAV123 | Success | 66.2 | >= 64.0 |
| DTB70 | Precision | 84.0 | >= 82.0 |
| DTB70 | Success | 64.8 | >= 63.0 |
| Throughput (GPU) | FPS | 258.7 | >= 180 (initial), >= 240 (optimized) |
| Throughput (CPU) | FPS | 59.4 | >= 40 |

## Current Code Assets
- `src/anima_lurcher/model/lgtrack.py` — LGTrackLite scaffold (SGLA + GGCA + ORR hooks)
- `src/anima_lurcher/model/attention.py` — GGCA implementation
- `src/anima_lurcher/model/sgla.py` — SGLA selector and similarity labels
- `src/anima_lurcher/model/occlusion.py` — Cox-inspired masking + ORR loss helper
- `src/anima_lurcher/yolo26.py` — YOLO26 lazy integration hook
- `scripts/download_data.sh` — shared-volume preflight and gated download stub

## Build Readiness Verdict
- Paper is usable for implementation and adaptation in Wave-10.
- Reproduction risk is moderate due to dataset/toolchain friction.
- Proceed with PRD execution, but keep CTO review open on red flags listed above.
