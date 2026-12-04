#!/usr/bin/env bash
#SBATCH --job-name=s12-single
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s12-single-%j.log
set -euo pipefail

cd /fs/gamma-projects/FFD3D/Junhui/spark_research
OUT="results/sprint12_pilot/single_check_Ours_t4_tr5"
rm -rf "$OUT"
bash runs/sprint12/run_one_arm.sh Ours adaptive 4 5 1 "$OUT" 8299
echo "SINGLE_EPISODE_DONE"
