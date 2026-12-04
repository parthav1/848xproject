#!/usr/bin/env bash
#SBATCH --job-name=attachment-heldout
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/slurm/attachment-heldout-%j.log
set -euo pipefail
ROOT=/fs/gamma-projects/FFD3D/Junhui/vox_research/research
RUN=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/$(date +%Y%m%d)_attachment_holdout_$SLURM_JOB_ID
export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
for seed in 11 23 31; do
  dest="$RUN/seed$seed"
  mkdir -p "$dest"
  set +e
  timeout 900 xvfb-run -a -s '-screen 0 1280x1024x24' \
    /fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python -u \
    "$ROOT/attachment_pilot.py" --seed "$seed" --motion-control --output "$dest" > "$dest/run.log" 2>&1
  code=$?
  set -e
  echo "$code" > "$dest/exit_code.txt"
done
