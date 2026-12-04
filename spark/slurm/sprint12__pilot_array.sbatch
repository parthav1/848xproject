#!/usr/bin/env bash
#SBATCH --job-name=s12-pilot
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=0-7%4
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/s12-pilot-%A_%a.log
set -euo pipefail

cd /fs/gamma-projects/FFD3D/Junhui/spark_research
bash runs/sprint12/pilot_shard.sh "${SLURM_ARRAY_TASK_ID}"
