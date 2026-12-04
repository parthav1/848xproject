#!/usr/bin/env bash
#SBATCH --job-name=s16-off
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --array=0-9%8
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s16-off-%A_%a.log
# Sprint 16 OFFICIAL headline + ablation ladder on the RESERVED official states (trial-offset 0, 5 states
# per task, NO --dev-placements), strict protocol. 10 goal tasks (perturbation=task), one array index per
# task; each index runs the 4 ablation arms sequentially on the SAME official states so the comparison is
# fair (identical states/instructions/planner/config; only the flags under test differ):
#   B0    : official SPARK Strict (no flags)                       -> baseline (expect ~22/50 aggregate)
#   place : --relation-place                                       -> placement controller only
#   iou   : --iou-dedupe                                           -> part-aware prompt dedupe only
#   both  : --relation-place --iou-dedupe                          -> Ours (headline)
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
T=$SLURM_ARRAY_TASK_ID
P=$((8600 + 10*T))
bash runs/sprint14/run_arm.sh B0    original $T 0 5 results/sprint16_official/b0/task$T    $((P+0))
bash runs/sprint14/run_arm.sh place original $T 0 5 results/sprint16_official/place/task$T $((P+1)) --relation-place
bash runs/sprint14/run_arm.sh iou   original $T 0 5 results/sprint16_official/iou/task$T   $((P+2)) --iou-dedupe
bash runs/sprint14/run_arm.sh both  original $T 0 5 results/sprint16_official/both/task$T  $((P+3)) --relation-place --iou-dedupe
echo OFFICIAL_DONE_task$T
