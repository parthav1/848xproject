#!/usr/bin/env bash
#SBATCH --job-name=r3-physdiag
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r3-physdiag-%A_%a.log
# Round 3: verbose servo at friction x0.3 (why 4/8?) and friction x1 control on the same dev states 1010-1017.
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
O=results/round3/phys_push
case $SLURM_ARRAY_TASK_ID in
 0) bash runs/sprint14/run_arm.sh sv_f03v original 5 1010 8 $O/servo_f0.3_verbose 8894 --dev-placements --push-servo --verbose --phys-friction 0.3 ;;
 1) bash runs/sprint14/run_arm.sh sv_f1 original 5 1010 8 $O/servo_f1 8895 --dev-placements --push-servo --verbose ;;
esac
