#!/bin/bash
# Start CARLA without a display — intended for salloc, SSH to a compute node, and
# minimal cluster images (sets XDG_RUNTIME_DIR, offscreen + no sound, default RPC 2000).
#
# Usage (from repo root, after `source scripts/common_env.sh`):
#   bash scripts/launch_carla_headless.sh
#
# Override flags or CARLA install:
#   CARLA_ROOT=/other/carla CARLA_EXTRA_ARGS="-RenderOffScreen -nosound -carla-rpc-port=3000" \
#     bash scripts/launch_carla_headless.sh

set -euo pipefail

CARLA_ROOT="${CARLA_ROOT:-/scratch/mcity_project_root/mcity_project/aryamanr/carla}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-${TMPDIR:-/tmp}/xdg-run-$USER}"
mkdir -p "$XDG_RUNTIME_DIR"

cd "$CARLA_ROOT"

# Matches scripts/smoke_test_datagen_local.sh default (localhost:2000).
CARLA_EXTRA_ARGS="${CARLA_EXTRA_ARGS:--RenderOffScreen -nosound -graphicsadapter=0 -carla-rpc-port=2000}"
./CarlaUE4.sh $CARLA_EXTRA_ARGS
