#!/usr/bin/env bash
#SBATCH --job-name=r2-final
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-9%8
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-final-%A_%a.log
# Round 2 FINAL eval on FRESH official states 5-14 (trial-offset 5, 10 states/task, no --dev-placements). Design frozen (Entry 25).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
T=$SLURM_ARRAY_TASK_ID
P=$((9000 + 10*T))
O=results/round2/final
bash runs/sprint14/run_arm.sh b0   original $T 5 10 $O/b0/task$T   $((P+0))
bash runs/sprint14/run_arm.sh push original $T 5 10 $O/push/task$T $((P+1)) --push-servo
bash runs/sprint14/run_arm.sh r1   original $T 5 10 $O/r1/task$T   $((P+2)) --relation-place --iou-dedupe
bash runs/sprint14/run_arm.sh all  original $T 5 10 $O/all/task$T  $((P+3)) --relation-place --iou-dedupe --push-servo
echo FINAL_DONE_$T
