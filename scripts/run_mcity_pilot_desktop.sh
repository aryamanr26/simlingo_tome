#!/bin/bash
# End-to-end desktop pilot:
#   1) Auto-generate mcity training/validation routes (skips if they already exist).
#   2) Run PDM-Lite desktop collection on a small subset.
#
# Prereq (must be running in other terminals):
#   - CARLA server:           scripts/launch_carla_headless.sh  (or launch_carla.sh on a display)
#   - Mcity map load:         scripts/launch_mcity.sh
#
# Usage:
#   bash scripts/run_mcity_pilot_desktop.sh                  # tiny pilot (default)
#   PILOT_NUM_ROUTES=20 COLLECT_ROUTE_LIMIT=4 \
#       bash scripts/run_mcity_pilot_desktop.sh              # bigger pilot

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/scripts/common_env.sh"

PILOT_NUM_ROUTES="${PILOT_NUM_ROUTES:-40}"
PILOT_VAL_FRACTION="${PILOT_VAL_FRACTION:-0.1}"
PILOT_MIN_LENGTH_M="${PILOT_MIN_LENGTH_M:-60}"
PILOT_MAX_LENGTH_M="${PILOT_MAX_LENGTH_M:-220}"
PILOT_SEED="${PILOT_SEED:-42}"
PILOT_CARLA_HOST="${CARLA_HOST:-localhost}"
PILOT_CARLA_PORT="${CARLA_PORT:-2000}"

ROUTES_OUTPUT_ROOT="${REPO_ROOT}/data/simlingo/mcity/McityMap"
TRAIN_DIR="${ROUTES_OUTPUT_ROOT}/routes_training"
VAL_DIR="${ROUTES_OUTPUT_ROOT}/routes_validation"

mkdir -p "${TRAIN_DIR}" "${VAL_DIR}"

# Skip regeneration if we already have enough XMLs.
existing_train_count=$(find "${TRAIN_DIR}" -maxdepth 1 -name '*.xml' | wc -l | tr -d ' ')
existing_val_count=$(find "${VAL_DIR}" -maxdepth 1 -name '*.xml' | wc -l | tr -d ' ')
existing_total=$((existing_train_count + existing_val_count))

echo "Existing mcity routes: train=${existing_train_count} val=${existing_val_count} total=${existing_total}"

if [[ "${existing_total}" -lt "${PILOT_NUM_ROUTES}" ]] || [[ "${FORCE_REGENERATE:-0}" == "1" ]]; then
    echo "Generating ${PILOT_NUM_ROUTES} mcity routes (seed=${PILOT_SEED})..."
    CARLA_HOST="${PILOT_CARLA_HOST}" CARLA_PORT="${PILOT_CARLA_PORT}" \
        python "${REPO_ROOT}/scripts/generate_mcity_routes.py" \
            --num-routes "${PILOT_NUM_ROUTES}" \
            --val-fraction "${PILOT_VAL_FRACTION}" \
            --min-length-m "${PILOT_MIN_LENGTH_M}" \
            --max-length-m "${PILOT_MAX_LENGTH_M}" \
            --seed "${PILOT_SEED}" \
            --output-root "${ROUTES_OUTPUT_ROOT}"
else
    echo "Already have ${existing_total} routes. Set FORCE_REGENERATE=1 to rebuild."
fi

# Default to a very small pilot so the user can quickly verify data shows up
# under database/... before scaling up.
export COLLECT_ROUTE_LIMIT="${COLLECT_ROUTE_LIMIT:-2}"
export COLLECT_LOCAL_MAX_PARALLEL="${COLLECT_LOCAL_MAX_PARALLEL:-1}"
export COLLECT_DATASET_PREFIX="${COLLECT_DATASET_PREFIX:-simlingo_mcity_pilot}"

echo "Running desktop pilot collection..."
bash "${REPO_ROOT}/scripts/run_collect_mcity_desktop.sh"
