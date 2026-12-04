#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
exec xvfb-run -a -s '-screen 0 1280x1024x24' \
  /fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python -u \
  "$ROOT/recovery_demo.py" --output "$ROOT/demo_results"
