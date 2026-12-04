#!/usr/bin/env bash
#SBATCH --job-name=r2-abl
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-9%8
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-abl-%A_%a.log
# Round 2 ABLATION (separates round-1 components, same fresh states 5-14) on FRESH official states 5-14 (trial-offset 5, 10 states/task, no --dev-placements). Design frozen (Entry 25).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
T=$SLURM_ARRAY_TASK_ID
P=$((9200 + 10*T))
O=results/round2/final
bash runs/sprint14/run_arm.sh place original $T 5 10 $O/place/task$T $((P+0)) --relation-place
bash runs/sprint14/run_arm.sh iou   original $T 5 10 $O/iou/task$T   $((P+1)) --iou-dedupe
bash runs/sprint14/run_arm.sh pobj  original $T 5 10 $O/pobj/task$T  $((P+2)) --relation-place --object-servo
echo ABL_DONE_$T
