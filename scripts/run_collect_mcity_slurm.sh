#!/bin/bash
set -euo pipefail

# Run from anywhere.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Load conda env + common PYTHONPATH setup.
source "${REPO_ROOT}/scripts/common_env.sh"

# Required cluster settings (override with env vars if needed).
export COLLECT_CODE_ROOT="${COLLECT_CODE_ROOT:-${REPO_ROOT}}"
export COLLECT_CARLA_ROOT="${COLLECT_CARLA_ROOT:-/scratch/mcity_project_root/mcity_project/aryamanr/carla}"
export COLLECT_USERNAME="${COLLECT_USERNAME:-${USER}}"
export COLLECT_PARTITION="${COLLECT_PARTITION:-YOUR_PARTITION}"

# Mcity route selection. Point at the auto-generated training/validation route tree.
# The route root is the repo's `data/` folder so scenario_type becomes
# `simlingo/mcity/McityMap/routes_training` (4 parts), which is what Simlingo's
# `{data_path}/data/simlingo/*/*/*/Town*` training glob expects after collection
# writes per-route folders named `Town_McityMap_Rep{R}_{idx}`.
export COLLECT_ROUTE_ROOT="${COLLECT_ROUTE_ROOT:-${REPO_ROOT}/data}"
export COLLECT_ROUTE_GLOB="${COLLECT_ROUTE_GLOB:-simlingo/mcity/McityMap/**/*.xml}"
export COLLECT_ROUTE_LIMIT="${COLLECT_ROUTE_LIMIT:-2}"  # Pilot size; set 0 for all routes.

# NOTE: the XML `town="McityMap_Main"` is what CARLA's load_world sees. COLLECT_MAP_NAME
# is only used for the per-route save folder name and must start with `Town` to match
# the Simlingo training glob.
export COLLECT_MAP_NAME="${COLLECT_MAP_NAME:-Town_McityMap}"
export COLLECT_DATASET_PREFIX="${COLLECT_DATASET_PREFIX:-simlingo_mcity_pilot}"
export COLLECT_REPETITIONS="${COLLECT_REPETITIONS:-1}"
export COLLECT_REPETITION_START="${COLLECT_REPETITION_START:-0}"
export COLLECT_AUTO_GENERATE_ROUTES="${COLLECT_AUTO_GENERATE_ROUTES:-1}"

# Optional: command run inside each Slurm worker after CARLA starts.
# Keep empty if not needed.
# Must target the worker's world port using {world_port}.
# Loader script reads CARLA_HOST / CARLA_PORT env vars.
DEFAULT_POST_CARLA_CMD='CARLA_HOST=localhost CARLA_PORT={world_port} python /scratch/mcity_project_root/mcity_project/aryamanr/mcity-digital-twin/CARLA/scripts/load_mcity_digital_twin.py'
export COLLECT_POST_CARLA_CMD="${COLLECT_POST_CARLA_CMD:-$DEFAULT_POST_CARLA_CMD}"

echo "Running mcity collection with:"
echo "  COLLECT_PARTITION=${COLLECT_PARTITION}"
echo "  COLLECT_ROUTE_ROOT=${COLLECT_ROUTE_ROOT}"
echo "  COLLECT_ROUTE_LIMIT=${COLLECT_ROUTE_LIMIT}"
echo "  COLLECT_MAP_NAME=${COLLECT_MAP_NAME}"
echo "  COLLECT_DATASET_PREFIX=${COLLECT_DATASET_PREFIX}"

# If generated mcity route XMLs are missing, create them first so collection
# does not fail immediately.
if [[ "${COLLECT_AUTO_GENERATE_ROUTES}" == "1" ]]; then
  route_count="$(python - <<'PY'
import glob
print(len(glob.glob("data/simlingo/mcity/McityMap/**/*.xml", recursive=True)))
PY
)"
  if [[ "${route_count}" == "0" ]]; then
    GEN_NUM_ROUTES="${PILOT_NUM_ROUTES:-40}"
    GEN_VAL_FRACTION="${PILOT_VAL_FRACTION:-0.1}"
    GEN_MIN_LENGTH_M="${PILOT_MIN_LENGTH_M:-60}"
    GEN_MAX_LENGTH_M="${PILOT_MAX_LENGTH_M:-220}"
    GEN_SEED="${PILOT_SEED:-42}"
    GEN_CARLA_HOST="${CARLA_HOST:-localhost}"
    GEN_CARLA_PORT="${CARLA_PORT:-2000}"

    echo "No generated route XMLs found under data/simlingo/mcity/McityMap."
    echo "Auto-generating ${GEN_NUM_ROUTES} routes (host=${GEN_CARLA_HOST}, port=${GEN_CARLA_PORT})..."
    CARLA_HOST="${GEN_CARLA_HOST}" CARLA_PORT="${GEN_CARLA_PORT}" \
      python "${REPO_ROOT}/scripts/generate_mcity_routes.py" \
        --num-routes "${GEN_NUM_ROUTES}" \
        --val-fraction "${GEN_VAL_FRACTION}" \
        --min-length-m "${GEN_MIN_LENGTH_M}" \
        --max-length-m "${GEN_MAX_LENGTH_M}" \
        --seed "${GEN_SEED}" \
        --output-root "${REPO_ROOT}/data/simlingo/mcity/McityMap"
  fi
fi

python "${REPO_ROOT}/collect_dataset_slurm.py"
