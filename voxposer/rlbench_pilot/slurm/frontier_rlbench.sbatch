#!/usr/bin/env bash
#SBATCH --job-name=vox-frontier
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --array=0-9%4
#SBATCH --output=frontier-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec .venv-client/bin/python tools/frontier_trial.py \
  --output "runs/frontier-${SLURM_ARRAY_JOB_ID}/seed${SLURM_ARRAY_TASK_ID}" \
  --seeds "${SLURM_ARRAY_TASK_ID}"
