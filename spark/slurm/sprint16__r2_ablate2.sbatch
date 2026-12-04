#!/usr/bin/env bash
#SBATCH --job-name=r2-abl2
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-5
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-abl2-%A_%a.log
# Round 2: separate release-height/target from the xy centring loop in relation_place (centre_iters=0), fresh states 5-14.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
TASKS=(1 2 4 6 8 9)
T=${TASKS[$SLURM_ARRAY_TASK_ID]}
bash runs/sprint14/run_arm.sh hgt original $T 5 10 results/round2/final/hgt/task$T $((9400+T)) --relation-place --place-centre-iters 0
echo DONE_$T
