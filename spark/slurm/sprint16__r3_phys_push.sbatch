#!/usr/bin/env bash
#SBATCH --job-name=r3-physpush
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r3-physpush-%A_%a.log
# Round 3 sensitivity map (dev states 1010-1017, t5 push): does an action-effect shift (friction x0.3 / x3) break open-loop exact push and the perception servo?
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
O=results/round3/phys_push
case $SLURM_ARRAY_TASK_ID in
 0) bash runs/sprint14/run_arm.sh ox_f03 original 5 1010 8 $O/open_f0.3 8890 --dev-placements --push-open-exact --phys-friction 0.3 ;;
 1) bash runs/sprint14/run_arm.sh ox_f3  original 5 1010 8 $O/open_f3   8891 --dev-placements --push-open-exact --phys-friction 3.0 ;;
 2) bash runs/sprint14/run_arm.sh sv_f03 original 5 1010 8 $O/servo_f0.3 8892 --dev-placements --push-servo --phys-friction 0.3 ;;
 3) bash runs/sprint14/run_arm.sh sv_f3  original 5 1010 8 $O/servo_f3   8893 --dev-placements --push-servo --phys-friction 3.0 ;;
esac
