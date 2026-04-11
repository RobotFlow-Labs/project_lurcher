# PRD-05: API & Docker Serving

> Module: LURCHER | Priority: P1
> Depends on: PRD-03
> Status: ✅ Code-ready (images built on demand)

## Objective
Provide a containerized serving interface for online tracking inference and health checks.

## Context (from paper)
Paper emphasizes real-time throughput; serving stack must preserve low-latency characteristics while exposing stable interfaces.

## Acceptance Criteria
- [ ] FastAPI app exposes `/health`, `/ready`, `/predict`.
- [ ] Docker serve target can run CPU smoke path.
- [ ] Request schema supports template/search frames and runtime backend hint.
- [ ] Basic load test script measures p50/p95 latency.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_lurcher/api.py` | FastAPI app | real-time requirement | 160 |
| `docker/Dockerfile.serve` | serving image | deployment | 70 |
| `docker/docker-compose.serve.yml` | local serving profile | deployment | 50 |
| `tests/test_api_smoke.py` | endpoint smoke tests | — | 70 |

## Architecture Detail (from paper)
### Inputs
- JSON/multipart payload with template/search images.

### Outputs
- Predicted box coordinates and score map summary.

### Algorithm
```python
@app.post("/predict")
def predict(req):
    template, search = decode(req)
    out = tracker(template, search)
    return serialize(out.pred_boxes, out.score_map)
```

## Dependencies
```toml
fastapi = ">=0.115"
uvicorn = ">=0.30"
```

## Data Requirements
| Asset | Size | Path | Download |
|---|---:|---|---|
| Test images | small | `tests/fixtures/` | local |

## Test Plan
```bash
pytest -q tests/test_api_smoke.py
uvicorn anima_lurcher.api:app --host 0.0.0.0 --port 8000
```

## References
- Depends on: PRD-03
- Feeds into: PRD-06, PRD-07
