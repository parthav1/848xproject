#!/usr/bin/env bash
#SBATCH --job-name=vox-research-monitor
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=12:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/slurm/monitor-%j.log
set -euo pipefail
ROOT=/fs/gamma-projects/FFD3D/Junhui/vox_research
PY=/fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python
for iteration in $(seq 1 140); do
  "$PY" "$ROOT/monitor.py" || echo "Snapshot failed; retry on next interval"
  sleep 300
done
# Renew the lightweight monitor; model/experiment jobs are never duplicated here.
sbatch "$ROOT/monitor.sbatch"
