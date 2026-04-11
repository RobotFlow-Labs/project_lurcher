# LURCHER — Production Readiness Checklist

> Used as the final gate before declaring the module "demo-ready" for
> the Shenzhen Robot Fair. Tick each box only when the corresponding
> command returns a green outcome. Each item maps to a PRD.

## Code quality (PRD-01 / PRD-02)

- [ ] `ruff check src tests` clean
- [ ] `ruff format --check src tests` clean
- [ ] `pytest -q` 100% green (current: 44+/44+)
- [ ] Dual-backend tests pass (`--backend cuda`, `--backend mlx`)
- [ ] No `# MOCK:` markers left inside production code paths

## Model (PRD-02 / PRD-03)

- [ ] LGTrackLite forward/back pass runs on CPU, CUDA, MLX
- [ ] Checkpoint loads with `torch.load(..., weights_only=True)`
- [ ] `anima_lurcher.production --self-check --backend cuda` → `ok: true`
- [ ] `anima_lurcher.production --self-check --backend cpu` → `ok: true`

## Evaluation (PRD-04)

- [ ] UAVDT, DTB70, UAV123 adapters return non-empty sequences
- [ ] Precision / Success metrics match phase-2 gates
- [ ] `reports/repro-2602.13636.md` updated with real numbers
- [ ] Paper delta table shows ΔPrec and ΔSucc

## Serving (PRD-05)

- [ ] `docker compose -f docker/docker-compose.serve.yml up lurcher-cpu` healthy
- [ ] `curl localhost:8080/health` returns `{status: ok}`
- [ ] `curl localhost:8080/ready` returns `{status: ready}`
- [ ] `POST /predict use_random=true` returns a pred_boxes array of shape [1, 4]
- [ ] `GET /metrics` shows non-empty latency samples after 5 warm-ups
- [ ] `docker compose --profile gpu up lurcher-gpu` healthy (inside server)

## ROS2 (PRD-06)

- [ ] `python ros2/launch/lurcher.launch.py` imports without errors
- [ ] `anima_lurcher.ros2.node.LurcherTracker` runs a CPU frame in <50 ms
- [ ] `/lurcher/bbox` topic publishes at ≥ 10 Hz in `anima-ros2-bridge`
- [ ] `/lurcher/state` heartbeat at 1 Hz
- [ ] Demo rosbag tracked end-to-end without desyncs

## Production hardening (PRD-07)

- [ ] Health tracker feeds `/metrics`
- [ ] Backend fallback path exercised (kill CUDA, assert CPU continues)
- [ ] `scripts/export_model.sh --check` passes on both Mac and GPU server
- [ ] Training report populated (reports/TRAINING_REPORT.md)
- [ ] Git commit id and config hash recorded in the reproduction report

## Release (Wave-10 integration)

- [ ] `anima_module.yaml` manifest consistent with registry
- [ ] HuggingFace repo `ilessio-aiflowlab/project_lurcher` pushed
- [ ] `.claude/hero.png` image committed
- [ ] README gallery updated with hero + metrics table
- [ ] NEXT_STEPS.md reflects "Status: COMPLETE"
