#!/usr/bin/env bash
#SBATCH --job-name=r3-ours
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-9
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r3-ours-%A_%a.log
# Round 3 OURS (relation-conditioned push termination + IoU dedupe; relation_place excluded: net negative) ONCE on the unseen official states 25-49, all 10 libero_goal tasks (perturbation=task). Only counts are read until the final comparison (no failure inspection, design must not depend on these states).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
T=$SLURM_ARRAY_TASK_ID
bash runs/sprint14/run_arm.sh ours original $T 25 25 results/round3/ours/task$T $((9200+T)) --push-servo --iou-dedupe
