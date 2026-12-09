#!/usr/bin/env bash
# Source this only in the simulator process, not the vLLM server environment.
sim_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export COPPELIASIM_ROOT="${COPPELIASIM_ROOT:-$sim_project_root/external/CoppeliaSim}"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export TMPDIR="$sim_project_root/.cache/tmp"
# Xvfb + Mesa software rendering avoids needing a privileged GPU X server.
export LIBGL_ALWAYS_SOFTWARE=1
export QT_QPA_PLATFORM=xcb
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p "$TMPDIR"
