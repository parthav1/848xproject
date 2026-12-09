#!/usr/bin/env bash
#SBATCH --job-name=button-stop
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --array=0-23%6
#SBATCH --output=button-stop-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
bundle="${1:-experiments/button/qwen14b.json}"
index="${SLURM_ARRAY_TASK_ID:?}"
seed=$((index / 4))
condition=(pause pause shift shift)
extra=()
if (( index % 2 )); then extra+=(--refresh-target); fi
output="runs/button-${SLURM_ARRAY_JOB_ID}/trial-$index"
mkdir -p "$(dirname "$output")"
mkdir "$output"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
exec timeout -k 15s 300s bash tools/run_simulator.sh .venv-client/bin/python -u tools/rlbench_episode.py \
  --task PushButton --seed "$seed" --output "$output" --replay-programs "$bundle" \
  --button-stop "${condition[index % 4]}" "${extra[@]}"
