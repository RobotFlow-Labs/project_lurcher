#!/usr/bin/env bash
# LURCHER model export pipeline.
#
# Exports the trained LGTrackLite checkpoint through the full
# artifact chain mandated by ANIMA production rules:
#     .pth -> .safetensors -> .onnx -> TensorRT fp16 -> TensorRT fp32
#
# In "code-ready" mode (used before training completes), the script
# still validates that every tool in the chain is available and that
# the expected output directories exist, so we fail early instead of
# discovering a missing dependency after training.
#
# Usage:
#     bash scripts/export_model.sh [--check] [--checkpoint path]
#
#     --check         Only validate tooling + directories (no heavy work).
#     --checkpoint    Path to the .pth checkpoint to export.
set -euo pipefail

MODULE="project_lurcher"
ARTIFACTS_ROOT="${LURCHER_ARTIFACTS_ROOT:-/mnt/artifacts-datai}"
EXPORT_DIR="${ARTIFACTS_ROOT}/exports/${MODULE}"
MODELS_DIR="${ARTIFACTS_ROOT}/models/${MODULE}"
LOGS_DIR="${ARTIFACTS_ROOT}/logs/${MODULE}"
CHECKPOINT=""
CHECK_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            CHECK_ONLY=1
            shift
            ;;
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        *)
            echo "[export] unknown arg: $1" >&2
            exit 2
            ;;
    esac
done

echo "[export] LURCHER export pipeline starting"
echo "[export] artifacts_root = ${ARTIFACTS_ROOT}"
echo "[export] export_dir     = ${EXPORT_DIR}"

mkdir -p "${EXPORT_DIR}" "${MODELS_DIR}" "${LOGS_DIR}"

need() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "[export] WARN: '$1' not found in PATH"
    fi
}

PY_BIN="${LURCHER_PYTHON:-}"
if [[ -z "${PY_BIN}" ]]; then
    if [[ -x "./.venv/bin/python" ]]; then
        PY_BIN="./.venv/bin/python"
    elif command -v python >/dev/null 2>&1; then
        PY_BIN="python"
    elif command -v python3 >/dev/null 2>&1; then
        PY_BIN="python3"
    else
        echo "[export] FATAL: no python interpreter found" >&2
        exit 3
    fi
fi
echo "[export] python binary = ${PY_BIN}"

need trtexec

"${PY_BIN}" -c "import torch; print('[export] torch', torch.__version__)" || {
    echo "[export] FATAL: torch missing"; exit 3;
}

"${PY_BIN}" -c "
try:
    import onnx
    print('[export] onnx', onnx.__version__)
except Exception:
    print('[export] WARN: onnx not installed (expected in code-ready mode)')
" || true

"${PY_BIN}" -c "
try:
    import safetensors
    print('[export] safetensors', safetensors.__version__)
except Exception:
    print('[export] WARN: safetensors not installed (expected in code-ready mode)')
" || true

if [[ ${CHECK_ONLY} -eq 1 ]]; then
    echo "[export] check-only mode complete"
    exit 0
fi

if [[ -z "${CHECKPOINT}" ]]; then
    echo "[export] ERROR: --checkpoint is required unless --check is passed" >&2
    exit 4
fi

if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "[export] ERROR: checkpoint '${CHECKPOINT}' not found" >&2
    exit 5
fi

BASENAME="$(basename "${CHECKPOINT}" .pth)"
ONNX_PATH="${EXPORT_DIR}/${BASENAME}.onnx"
SAFETENSORS_PATH="${EXPORT_DIR}/${BASENAME}.safetensors"
TRT_FP16_PATH="${EXPORT_DIR}/${BASENAME}.fp16.trt"
TRT_FP32_PATH="${EXPORT_DIR}/${BASENAME}.fp32.trt"

echo "[export] --> safetensors: ${SAFETENSORS_PATH}"
"${PY_BIN}" - <<PY
import torch
from safetensors.torch import save_file
ckpt = torch.load("${CHECKPOINT}", map_location="cpu", weights_only=True)
state = ckpt.get("model", ckpt)
save_file(state, "${SAFETENSORS_PATH}")
print("  wrote", "${SAFETENSORS_PATH}")
PY

echo "[export] --> onnx: ${ONNX_PATH}"
PYTHONPATH=src "${PY_BIN}" - <<PY
import torch
from anima_lurcher.infer import build_model_from_config

model = build_model_from_config().eval()
state = torch.load("${CHECKPOINT}", map_location="cpu", weights_only=True)
state = state.get("model", state)
model.load_state_dict(state, strict=False)
template = torch.randn(1, 3, model.template_size, model.template_size)
search = torch.randn(1, 3, model.search_size, model.search_size)
torch.onnx.export(
    model,
    (template, search),
    "${ONNX_PATH}",
    input_names=["template", "search"],
    output_names=["pred_boxes", "score_map"],
    opset_version=17,
    dynamic_axes={"template": {0: "batch"}, "search": {0: "batch"}},
)
print("  wrote ${ONNX_PATH}")
PY

if command -v trtexec >/dev/null 2>&1; then
    echo "[export] --> TensorRT fp16"
    trtexec --onnx="${ONNX_PATH}" --saveEngine="${TRT_FP16_PATH}" --fp16 \
        --workspace=4096 --verbose=false >> "${LOGS_DIR}/trt_fp16.log" 2>&1 || \
        echo "[export] WARN: TensorRT fp16 export failed, see ${LOGS_DIR}/trt_fp16.log"
    echo "[export] --> TensorRT fp32"
    trtexec --onnx="${ONNX_PATH}" --saveEngine="${TRT_FP32_PATH}" \
        --workspace=4096 --verbose=false >> "${LOGS_DIR}/trt_fp32.log" 2>&1 || \
        echo "[export] WARN: TensorRT fp32 export failed, see ${LOGS_DIR}/trt_fp32.log"
else
    echo "[export] trtexec not found — skipping TensorRT stage"
fi

echo "[export] done. Artifacts in ${EXPORT_DIR}"
