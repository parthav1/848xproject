#!/usr/bin/env bash
#SBATCH --job-name=vox-e2-sim
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=gamma-huge-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH --time=00:30:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/vox_wt_e2/runs/slurm/%x-%j.log
# Usage: sbatch stage02/sim.sbatch <out_dir> <script.py relative to the repo> [args...]
# Runs one simulator script from a snapshot of the committed HEAD of REPO (default: this worktree).
set -euo pipefail
REPO=${REPO:-/fs/gamma-projects/FFD3D/Junhui/vox_wt_e2}
OUT=${1:?out dir}; SCRIPT=${2:?script}; shift 2
mkdir -p "$OUT"
CODE="$OUT/code_$SLURM_JOB_ID"; mkdir -p "$CODE"
git -C "$REPO" archive HEAD | tar -x -C "$CODE"
{ git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --porcelain; } > "$CODE/git_state.txt"
mkdir -p "$CODE/voxposer_src/cache"
export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export PYTHONDONTWRITEBYTECODE=1
cd "$OUT"
xvfb-run -a -n $((1000 + SLURM_JOB_ID % 7000)) -s '-screen 0 1280x1024x24' \
 /fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python -u "$CODE/$SCRIPT" "$@" > "$OUT/$(basename "$SCRIPT").out" 2>&1
