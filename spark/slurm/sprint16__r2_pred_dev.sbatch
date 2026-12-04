#!/usr/bin/env bash
#SBATCH --job-name=r2-preddev
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-1
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-preddev-%A_%a.log
# H-PRED dev on t5, dev states 1010-1015 (B0 0/6, geom push_servo v2 5/6): array 0 = VLM predicate, 1 = oracle poll (NON-STRICT upper bound).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
if [ $SLURM_ARRAY_TASK_ID = 0 ]; then
  bash runs/sprint14/run_arm.sh vlm original 5 1010 6 results/round2/pred_dev/vlm 8870 --dev-placements --verbose --push-pred vlm
else
  bash runs/sprint14/run_arm_oracle.sh oracle original 5 1010 6 results/round2/pred_dev/oracle 8871 --dev-placements --verbose
fi
