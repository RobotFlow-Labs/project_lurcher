# LURCHER — Training Report (Template)

> Paper: Layer-Guided UAV Tracking (arXiv:2602.13636)
> Module: LURCHER (Wave-10 WARDOG #26, T3 / 40)
> Status: **PENDING TRAINING** — GPUs 2-7 currently reserved for the
> NIGHTHAWK HiRes mega dataset build. Training will resume once
> `/mnt/train-data/datasets/nighthawk_mega_highres/DONE.flag` appears.

## How this file gets filled

When training starts, the train loop calls
`anima_lurcher.production.run_self_check()` and
`anima_lurcher.production.environment_fingerprint()` and writes the
results here. Until then, the file documents the config lock and the
acceptance gates so reviewers can see what "done" looks like.

## Config Lock

| Hyperparameter | Value | Paper Ref |
|---|---|---|
| Backbone | DeiT-tiny ViT (12 blocks) | §4.1(1) |
| Saturation layer `l*` | 8 | §4.1(1), §4.3.1 |
| Template / Search | 128 / 256 | §4.1(1) |
| SGLA selector | 3-layer MLP, hidden 160 | §3.3 |
| Training epochs | 120 | §4.1(2) |
| Matching pairs / epoch | 60k | §4.1(2) |
| Optimizer | AdamW | §4.1(2) |
| LR (head) | 4e-4 | §4.1(2) |
| LR (backbone + selector) | 4e-5 | §4.1(2) |
| LR schedule | ×0.1 @ epoch 80 | §4.1(2) |
| Mixed precision | bf16 on CUDA | ANIMA rule |
| Seed | 42 | ANIMA rule |
| Datasets (train) | LaSOT, COCO17, TrackingNet, GOT-10k | §4 |
| Datasets (eval) | DTB70, UAVDT, UAV123 | §4 |

Config hash will be populated by:

```bash
PYTHONPATH=src python -m anima_lurcher.production \
  --config-hash-from configs/default_dump.json
```

## Acceptance Gates

| Benchmark | Metric | Paper | Phase-2 gate | Phase-3 gate |
|---|---|---:|---:|---:|
| DTB70 | Precision | 84.0 | ≥ 82.0 | ≥ 84.0 |
| DTB70 | Success | 64.8 | ≥ 63.0 | ≥ 64.8 |
| UAVDT | Precision | 82.8 | ≥ 80.0 | ≥ 82.0 |
| UAVDT | Success | 60.4 | ≥ 58.0 | ≥ 60.0 |
| UAV123 | Precision | 84.3 | ≥ 82.0 | ≥ 84.0 |
| UAV123 | Success | 66.2 | ≥ 64.0 | ≥ 66.0 |
| Throughput (L4) | FPS | 258.7* | ≥ 180 | ≥ 240 |

\* Paper value was measured on a different GPU; treat it as an upper
reference. Our target is the L4-specific phase gate.

## Environment Fingerprint (template)

```json
{
  "lurcher_version": "0.2.0",
  "python": "",
  "platform": "",
  "torch": "",
  "cuda_available": "",
  "cuda_device_count": "",
  "git_commit": ""
}
```

## Export Artifacts (produced by `scripts/export_model.sh`)

| Format | Path pattern | Required |
|---|---|---|
| PyTorch state_dict | `{models}/lurcher_epochXXX.pth` | ✅ |
| SafeTensors | `{exports}/lurcher_epochXXX.safetensors` | ✅ |
| ONNX (opset 17) | `{exports}/lurcher_epochXXX.onnx` | ✅ |
| TensorRT FP16 | `{exports}/lurcher_epochXXX.fp16.trt` | ✅ |
| TensorRT FP32 | `{exports}/lurcher_epochXXX.fp32.trt` | ✅ |

Where `{models}` = `/mnt/artifacts-datai/models/project_lurcher` and
`{exports}` = `/mnt/artifacts-datai/exports/project_lurcher`.

## Dual-backend parity (MLX + CUDA)

- `--backend cuda`: fp32 atol ≤ 1e-4, fp16 atol ≤ 1e-2
- `--backend mlx`: Apple Silicon development reference
- Parity test: run both backends on the same seed, assert pred_boxes
  and score_map within tolerance.

## Post-training checklist

- [ ] Full `pytest` suite still green
- [ ] Docker image `anima/lurcher-serve:cuda` healthy
- [ ] `anima_lurcher.production --self-check` returns `ok: true`
- [ ] ROS2 node heartbeats at ≥ 1 Hz
- [ ] Reproduction report updated with real numbers
- [ ] Pushed to `ilessio-aiflowlab/project_lurcher` on HuggingFace
