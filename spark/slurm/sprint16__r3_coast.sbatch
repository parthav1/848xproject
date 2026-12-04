#!/usr/bin/env bash
#SBATCH --job-name=r3-coast
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r3-coast-%A_%a.log
# Round 3: push_servo + push_coast (effect estimated from interaction history) on dev states 1010-1017, friction x0.3 / x1 / x3.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
O=results/round3/phys_push
case $SLURM_ARRAY_TASK_ID in
 0) bash runs/sprint14/run_arm.sh co_f03 original 5 1010 8 $O/coast_f0.3 8896 --dev-placements --push-servo --push-coast --verbose --phys-friction 0.3 ;;
 1) bash runs/sprint14/run_arm.sh co_f1  original 5 1010 8 $O/coast_f1   8897 --dev-placements --push-servo --push-coast --verbose ;;
 2) bash runs/sprint14/run_arm.sh co_f3  original 5 1010 8 $O/coast_f3   8898 --dev-placements --push-servo --push-coast --verbose --phys-friction 3.0 ;;
esac
