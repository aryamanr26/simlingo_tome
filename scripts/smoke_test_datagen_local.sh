#!/bin/bash
#
# Datagen smoke test — interactive use only (no Slurm batch).
#
# This script does NOT use sbatch/srun for job submission. It runs python in the current
# shell. Typical use: salloc to a GPU node, then 3 SSH sessions (or tmux panes) on that
# same node: (1) launch_carla.sh, (2) launch_mcity.sh, (3) this script. Open OnDemand is
# optional; same three steps in separate terminals if you use a GUI.
#
# Typical flow:
#   Shell 1: source scripts/common_env.sh && bash scripts/launch_carla_headless.sh
#   Shell 2: source scripts/common_env.sh && bash scripts/launch_mcity.sh
#   Shell 3: source scripts/common_env.sh && bash scripts/smoke_test_datagen_local.sh
#
# Success: under SAVE_PATH, a route subfolder with rgb/0000.jpg, boxes/, measurements/, ...
#
# Optional env: SMOKE_ROUTE, SMOKE_SAVE_ROOT, SMOKE_CARLA_PORT, SMOKE_TM_PORT,
#               SMOKE_TOWN, SMOKE_CHECKPOINT, SMOKE_TM_SEED, SMOKE_TIMEOUT
#   SMOKE_AUTO_BEV_H5=1 (default) — if BEV .h5 for TOWN is missing, run
#   scripts/generate_bev_h5_current_world.py first (requires CARLA + map already loaded).
#   SMOKE_AUTO_BEV_H5=0 — fail fast with instructions instead of generating.
#
set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/scripts/common_env.sh"

# ---------------------------------------------------------------------------
# Python / Leaderboard stack (desktop; must win over Bench2Drive on PYTHONPATH)
# ---------------------------------------------------------------------------
export PYTHONPATH="${REPO_ROOT}/leaderboard_autopilot:${REPO_ROOT}/scenario_runner_autopilot:${CARLA_ROOT}/PythonAPI/carla${PYTHONPATH:+:$PYTHONPATH}"
export SCENARIO_RUNNER_ROOT="${REPO_ROOT}/scenario_runner_autopilot"

# ---------------------------------------------------------------------------
# Smoke parameters (defaults suit Mcity + one short route)
# ---------------------------------------------------------------------------
SMOKE_ROUTE="${SMOKE_ROUTE:-${REPO_ROOT}/leaderboard/data/mcity_split/mcity_001.xml}"
# Timestamp so AutoPilot save dir (exist_ok=False) does not clash on re-run.
SMOKE_SAVE_ROOT="${SMOKE_SAVE_ROOT:-${REPO_ROOT}/database/smoke_datagen_$(date +%Y%m%d_%H%M%S)}"
SMOKE_CARLA_PORT="${SMOKE_CARLA_PORT:-2000}"
SMOKE_TM_PORT="${SMOKE_TM_PORT:-8000}"
SMOKE_TOWN="${SMOKE_TOWN:-McityMap/McityMap_Main}"
SMOKE_REPETITION="${SMOKE_REPETITION:-0}"
SMOKE_TM_SEED="${SMOKE_TM_SEED:-42}"
SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-600}"
SMOKE_CHECKPOINT="${SMOKE_CHECKPOINT:-${SMOKE_SAVE_ROOT}/mcity_001_result.json}"

export DATAGEN=1
export SAVE_PATH="${SMOKE_SAVE_ROOT}"
export TOWN="${SMOKE_TOWN}"
export REPETITION="${SMOKE_REPETITION}"

AGENT="${REPO_ROOT}/team_code/data_agent.py"
EVALUATOR="${REPO_ROOT}/leaderboard_autopilot/leaderboard/leaderboard_evaluator_local.py"

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
if [[ ! -f "${SMOKE_ROUTE}" ]]; then
  echo "ERROR: route file not found: ${SMOKE_ROUTE}" >&2
  exit 1
fi

mkdir -p "$(dirname "${SMOKE_CHECKPOINT}")"
mkdir -p "${SAVE_PATH}"

# DataAgent / chauffeurnet need: team_code/birds_eye_view/maps_2ppm_cv/<MapBasename>.h5
# MapBasename = last path segment of TOWN (McityMap/McityMap_Main -> McityMap_Main.h5).
TOWN_BASENAME="${SMOKE_TOWN##*/}"
BEV_H5="${REPO_ROOT}/team_code/birds_eye_view/maps_2ppm_cv/${TOWN_BASENAME}.h5"
if [[ ! -f "${BEV_H5}" ]]; then
  if [[ "${SMOKE_AUTO_BEV_H5:-1}" == "1" ]]; then
    echo "Missing BEV map cache: ${BEV_H5}"
    echo "  Generating from the current CARLA world (port ${SMOKE_CARLA_PORT}; map must already be loaded)..."
    echo "  This can take several minutes on a large map."
    python -u "${REPO_ROOT}/scripts/generate_bev_h5_current_world.py" \
      --host localhost \
      --port "${SMOKE_CARLA_PORT}" \
      --pixels-per-meter 2.0
  else
    echo "ERROR: Missing BEV file required by data_agent: ${BEV_H5}" >&2
    echo "  With CARLA and the target map running, either:" >&2
    echo "    SMOKE_AUTO_BEV_H5=1 bash $0" >&2
    echo "  or:" >&2
    echo "    python ${REPO_ROOT}/scripts/generate_bev_h5_current_world.py --port ${SMOKE_CARLA_PORT}" >&2
    exit 1
  fi
fi

echo "=== Datagen smoke test (interactive desktop, not sbatch) ==="
echo "  Route:       ${SMOKE_ROUTE}"
echo "  SAVE_PATH:   ${SAVE_PATH}"
echo "  TOWN / REP:  ${TOWN} / ${REPETITION}"
echo "  CARLA port:  ${SMOKE_CARLA_PORT}   TM port: ${SMOKE_TM_PORT}"
echo "  Checkpoint:  ${SMOKE_CHECKPOINT}"
echo "  Prereq:      CARLA + Mcity already running (this script does not start them)."
echo

# ---------------------------------------------------------------------------
# Run evaluator in the foreground (single process, desktop)
# ---------------------------------------------------------------------------
python -u "${EVALUATOR}" \
  --host=localhost \
  --port="${SMOKE_CARLA_PORT}" \
  --traffic-manager-port="${SMOKE_TM_PORT}" \
  --traffic-manager-seed="${SMOKE_TM_SEED}" \
  --routes="${SMOKE_ROUTE}" \
  --repetitions=1 \
  --track=MAP \
  --agent="${AGENT}" \
  --agent-config="${SMOKE_ROUTE}" \
  --checkpoint="${SMOKE_CHECKPOINT}" \
  --resume=0 \
  --timeout="${SMOKE_TIMEOUT}" \
  --debug=0

# ---------------------------------------------------------------------------
# Verify output
# ---------------------------------------------------------------------------
echo
echo "Smoke run finished. Looking for first saved RGB frame under SAVE_PATH:"
find "${SAVE_PATH}" -name '0000.jpg' 2>/dev/null | head -5 \
  || echo "  (no 0000.jpg found — check evaluator output and route completion)"
