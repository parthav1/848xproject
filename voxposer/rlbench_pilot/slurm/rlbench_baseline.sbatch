#!/usr/bin/env bash
# One array task per model, on the same GPU type and episode protocol.
#SBATCH --job-name=voxposer-baseline
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --array=0-2%3
#SBATCH --output=baseline-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the 848xproject root}"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
models=(
  Qwen/Qwen2.5-Coder-14B-Instruct
  Qwen/Qwen2.5-Coder-32B-Instruct-AWQ
  Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8
)
model_index="${SLURM_ARRAY_TASK_ID:?Submit this launcher as an array}"
printf 'Baseline model: %s\n' "${models[$model_index]}"
exec .venv-client/bin/python tools/run_qwen_trial.py \
  --model "${models[$model_index]}" --workload rlbench \
  --tasks PushButton TakeLidOffSaucepan --seeds 0 1 2 3 4 5 6 7 8 9 \
  --episode-timeout 300
