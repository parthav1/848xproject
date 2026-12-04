#!/usr/bin/env bash
#SBATCH --job-name=s14-probe
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --array=0-0
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s14-probe-%A_%a.log
set -euo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
source scripts/env.sh
export SPARK_NO_ORACLE=1
mkdir -p results/sprint14_probe
T=2   # array 0 -> task 0, 1 -> task 5
python scripts/grounding_probe.py $T 1000 30 results/sprint14_probe/task${T}_joint.json
