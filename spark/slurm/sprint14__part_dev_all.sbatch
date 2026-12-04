#!/usr/bin/env bash
#SBATCH --job-name=s14-part
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-4
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s14-part-%A_%a.log
# arm: iou dedupe + part-on-whole grounding (M2), dev placements 1000-1003
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
for T in $((2*SLURM_ARRAY_TASK_ID)) $((2*SLURM_ARRAY_TASK_ID+1)); do
  bash runs/sprint14/run_arm.sh part original $T 1000 4 results/sprint14_part/task$T $((8550+T)) --dev-placements
done
echo DONE
