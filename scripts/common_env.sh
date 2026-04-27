#!/usr/bin/env bash

# Only enable strict mode when executed directly.
# When sourced in an interactive terminal, forcing `set -e` can kill the shell
# on any non-zero command (shows up as terminal "crash").
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  set -euo pipefail
fi

# Shared environment bootstrap for local CARLA tooling.

REPO_ROOT="/home/aryamanr/simlingo_tome"
CARLA_ROOT_DEFAULT="/scratch/mcity_project_root/mcity_project/aryamanr/carla"
CARLA_ROOT="${CARLA_ROOT:-$CARLA_ROOT_DEFAULT}"

if ! command -v conda >/dev/null 2>&1; then
  echo "[common_env] conda not found in PATH" >&2
  exit 1
fi

# Ensure `conda activate` works in non-interactive shells.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate simlingo

CARLA_PY_API="$CARLA_ROOT/PythonAPI/carla"

export CARLA_ROOT
export SCENARIO_RUNNER_ROOT="$REPO_ROOT/Bench2Drive/scenario_runner"

if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="$PYTHONPATH:$REPO_ROOT:$REPO_ROOT/Bench2Drive/leaderboard:$REPO_ROOT/Bench2Drive/scenario_runner:$CARLA_PY_API"
else
  export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/Bench2Drive/leaderboard:$REPO_ROOT/Bench2Drive/scenario_runner:$CARLA_PY_API"
fi
