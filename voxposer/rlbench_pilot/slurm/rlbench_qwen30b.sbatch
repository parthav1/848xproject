#!/usr/bin/env bash
# Same tasks/seeds as the 14B pilot; BF16 weights require an 80 GB-class GPU.
#SBATCH --job-name=voxposer-rlbench30b
#SBATCH --account=scavenger
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=rlbench-qwen30b-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the 848xproject root}"
export OMP_NUM_THREADS=4
exec .venv-client/bin/python tools/run_qwen_trial.py \
  --model Qwen/Qwen3-Coder-30B-A3B-Instruct --workload rlbench \
  --tasks PushButton TakeLidOffSaucepan --seeds 0 1
