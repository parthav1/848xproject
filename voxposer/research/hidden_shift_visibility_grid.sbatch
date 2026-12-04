#!/usr/bin/env bash
#SBATCH --job-name=vox-hidden-grid
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/slurm/hidden-grid-%j.log
set -euo pipefail
ROOT=/fs/gamma-projects/FFD3D/Junhui/vox_research/research
RUN=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/$(date +%Y%m%d)_hidden_shift_visibility_grid_$SLURM_JOB_ID
export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
exec timeout 1000 xvfb-run -a -s '-screen 0 1280x1024x24' \
 /fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python -u "$ROOT/hidden_shift_visibility_grid.py" \
 --output "$RUN"
