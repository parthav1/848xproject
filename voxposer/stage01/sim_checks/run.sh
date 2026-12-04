#!/usr/bin/env bash
export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
D=${OUT:?set OUT to the output dir}; S=$(dirname "$(readlink -f "$0")")
cd "$D"
xvfb-run -a -n 1700 -s '-screen 0 1280x1024x24' /fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python -u $S/${1:-shape_props.py} > $D/${1:-shape_props.py}.out 2>&1
