#!/usr/bin/env bash
#SBATCH --job-name=clutter-ref
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --array=0-5%6
#SBATCH --output=clutter-ref-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
seed="${SLURM_ARRAY_TASK_ID:?}"
out="runs/clutter-reference-${SLURM_ARRAY_JOB_ID}/seed-$seed"
mkdir -p "$(dirname "$out")"
mkdir "$out"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
exec timeout -k 15s 300s bash tools/run_simulator.sh .venv-client/bin/python -u tools/rlbench_episode.py \
  --task PushButton --seed "$seed" --clutter-count 0 --output "$out" \
  --replay-programs experiments/button/qwen14b.json
