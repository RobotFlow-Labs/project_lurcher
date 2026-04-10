#!/usr/bin/env bash
# LURCHER dataset preflight. Does not download by default.
set -euo pipefail

SHARED="${DATASET_DIR:-/Volumes/AIFlowDev/RobotFlowLabs/datasets}"
STAGING="${SHARED}/wave10_staging"

check_path() {
  local name="$1"
  local pattern="$2"
  echo "[check] ${name}"
  find "${SHARED}" -maxdepth 4 -iname "*${pattern}*" 2>/dev/null | head -n 5 || true
}

echo "Checking shared volume at ${SHARED}..."
if [ ! -d "${SHARED}" ]; then
  echo "ERROR: shared volume is not mounted: ${SHARED}"
  exit 1
fi

check_path "VisDrone" "visdrone"
check_path "UAVDT" "uavdt"
check_path "DroneVehicle" "dronevehicle"
check_path "SeaDronesSee" "seadronessee"
check_path "1.8M internal UAV" "mega"

if [ "${1:-}" = "--download" ]; then
  echo "Download gate is closed for this stage. Skipping downloads by design."
  exit 2
fi

echo "Dataset preflight complete."
echo "To attempt gated downloads later, rerun with --download after approval."
