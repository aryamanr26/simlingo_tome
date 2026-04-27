#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

python "$SCRIPT_DIR/follow_ego_spectator.py" \
  --host localhost \
  --port 2000 \
  --mode chase \
  "$@"