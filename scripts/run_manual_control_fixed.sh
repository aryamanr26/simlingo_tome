#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

python "$CARLA_ROOT/PythonAPI/examples/manual_control.py" \
  --host localhost \
  --port 2000 \
  --filter "vehicle.tesla.model3" \
  --rolename hero \
  "$@"
