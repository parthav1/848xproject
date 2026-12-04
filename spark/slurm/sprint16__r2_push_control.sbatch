#!/usr/bin/env bash
#SBATCH --job-name=r2-pushctl
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-pushctl-%A_%a.log
# Supervisor exp 3: is the t5 gain "stop at the aim" (open loop, exact length) or closed-loop perception? Fresh official states 15-24,
# arms: open_exact lat 0 / open_exact lat +4cm / servo lat 0 / servo lat +4cm (injected execution error on the first push line).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
O=results/round2/push_control
case $SLURM_ARRAY_TASK_ID in
 0) bash runs/sprint14/run_arm.sh ox0  original 5 15 10 $O/open_lat0  8880 --push-open-exact ;;
 1) bash runs/sprint14/run_arm.sh ox4  original 5 15 10 $O/open_lat4  8881 --push-open-exact --push-start-lateral 0.04 ;;
 2) bash runs/sprint14/run_arm.sh sv0  original 5 15 10 $O/servo_lat0 8882 --push-servo ;;
 3) bash runs/sprint14/run_arm.sh sv4  original 5 15 10 $O/servo_lat4 8883 --push-servo --push-start-lateral 0.04 ;;
esac
