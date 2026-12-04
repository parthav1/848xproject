#!/usr/bin/env bash
#SBATCH --job-name=s13-diag
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:50:00
#SBATCH --array=0-1
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s13-diag-%A_%a.log
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
TASKS=(0 5)
TID=${TASKS[$SLURM_ARRAY_TASK_ID]}
OUT=results/sprint13_diag/task_$TID
rm -rf "$OUT"
bash runs/sprint12/run_one_arm.sh B0 original $TID 0 5 "$OUT" $((8300+TID))
echo DIAG_DONE
