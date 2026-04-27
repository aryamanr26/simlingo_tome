#!/bin/bash

# Minimal CARLA start (default UE flags). For SSH / salloc / no display, use
# scripts/launch_carla_headless.sh instead.

CARLA_ROOT="${CARLA_ROOT:-/scratch/mcity_project_root/mcity_project/aryamanr/carla}"
cd "$CARLA_ROOT"

./CarlaUE4.sh
