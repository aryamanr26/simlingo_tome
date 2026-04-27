#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/scripts/common_env.sh"

export COLLECT_CODE_ROOT="${COLLECT_CODE_ROOT:-${REPO_ROOT}}"
export COLLECT_CARLA_ROOT="${COLLECT_CARLA_ROOT:-/scratch/mcity_project_root/mcity_project/aryamanr/carla}"
# Point at the auto-generated mcity training/validation route tree. The route root
# is the repo's `data/` folder so the scenario_type path picked up by the collector
# ends up being `simlingo/mcity/McityMap/routes_training` (4 parts) which satisfies
# Simlingo's `{data_path}/data/simlingo/*/*/*/Town*` training glob once collection
# writes per-route folders named `Town_McityMap_Rep{R}_{idx}`.
export COLLECT_ROUTE_ROOT="${COLLECT_ROUTE_ROOT:-${REPO_ROOT}/data}"
export COLLECT_ROUTE_GLOB="${COLLECT_ROUTE_GLOB:-simlingo/mcity/McityMap/**/*.xml}"
export COLLECT_ROUTE_LIMIT="${COLLECT_ROUTE_LIMIT:-2}"
# NOTE: the XML `town="McityMap_Main"` is what CARLA's load_world sees. COLLECT_MAP_NAME
# is only used for naming the per-route save folder (needs to start with `Town` to
# match the Simlingo glob).
export COLLECT_MAP_NAME="${COLLECT_MAP_NAME:-Town_McityMap}"
export COLLECT_DATASET_PREFIX="${COLLECT_DATASET_PREFIX:-simlingo_mcity_desktop}"
export COLLECT_REPETITIONS="${COLLECT_REPETITIONS:-1}"
export COLLECT_REPETITION_START="${COLLECT_REPETITION_START:-0}"
export COLLECT_LOCAL_MAX_PARALLEL="${COLLECT_LOCAL_MAX_PARALLEL:-1}"
export COLLECT_MAX_RETRIES="${COLLECT_MAX_RETRIES:-3}"
export COLLECT_POLL_SECONDS="${COLLECT_POLL_SECONDS:-15}"

# Optional. Keep empty if your CARLA instance already has mcity loaded.
# Use env vars for the loader (it reads CARLA_HOST / CARLA_PORT).
DEFAULT_POST_CARLA_CMD='CARLA_HOST=localhost CARLA_PORT={world_port} python /scratch/mcity_project_root/mcity_project/aryamanr/mcity-digital-twin/CARLA/scripts/load_mcity_digital_twin.py'
export COLLECT_POST_CARLA_CMD="${COLLECT_POST_CARLA_CMD:-$DEFAULT_POST_CARLA_CMD}"

echo "Running desktop mcity collection with:"
echo "  COLLECT_ROUTE_ROOT=${COLLECT_ROUTE_ROOT}"
echo "  COLLECT_ROUTE_LIMIT=${COLLECT_ROUTE_LIMIT}"
echo "  COLLECT_LOCAL_MAX_PARALLEL=${COLLECT_LOCAL_MAX_PARALLEL}"
echo "  COLLECT_MAP_NAME=${COLLECT_MAP_NAME}"
echo "  COLLECT_DATASET_PREFIX=${COLLECT_DATASET_PREFIX}"

python "${REPO_ROOT}/collect_dataset_desktop.py"
