# PRD-07: Production Hardening & Export

> Module: LURCHER | Priority: P2
> Depends on: PRD-04, PRD-06
> Status: ✅ Code-ready (template report locked, exports scripted, self-check green on CPU)

## Objective
Harden module reliability, observability, and deployment artifacts for sustained Wave-10 operations and demo readiness.

## Context (from paper)
Paper demonstrates strong speed/accuracy tradeoff; production must maintain this under operational constraints and degraded scenarios.

## Acceptance Criteria
- [ ] Structured error handling and fallback backend logic implemented.
- [ ] Metrics and health telemetry exported (latency, fps, failure counters).
- [ ] Model export path documented (`.pth` -> `.onnx` -> backend-specific runtime).
- [ ] Reproducibility report includes config hash, dataset version, and commit id.
- [ ] Final production checklist completed.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_lurcher/production.py` | reliability guards | operationalization | 140 |
| `scripts/export_model.sh` | export pipeline | deployment | 70 |
| `reports/TRAINING_REPORT.md` | benchmark + config lock | §4 metrics | 120 |
| `docs/PRODUCTION_CHECKLIST.md` | launch readiness checklist | operations | 80 |

## Architecture Detail (from paper)
### Inputs
- Trained checkpoints + reproducibility metadata.

### Outputs
- Versioned deployment artifacts and operational reports.

### Algorithm
```python
if backend_unavailable:
    fallback_to_cpu_with_alert()
track_latency_and_fps()
emit_health_counters()
```

## Dependencies
```toml
onnx = ">=1.16"
```

## Data Requirements
| Asset | Size | Path | Download |
|---|---:|---|---|
| Final checkpoints | TBD | model volume | internal |
| Benchmark logs | TBD | `reports/` | generated |

## Test Plan
```bash
python scripts/export_model.sh
python -m anima_lurcher.production --self-check
```

## References
- Paper: §4.2, Table 1/2
- Depends on: PRD-04, PRD-06
