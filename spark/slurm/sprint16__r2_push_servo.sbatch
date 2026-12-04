#!/usr/bin/env bash
#SBATCH --job-name=r2-pushservo
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-pushservo-%j.log
# Round 2: push_servo on t5, same dev states 1010-1015 as results/round2/push_diag/b0 (B0 0/6).
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
bash runs/sprint14/run_arm.sh push original 5 1010 6 results/round2/push_diag/servo2 8857 --dev-placements --verbose --push-servo
