#!/usr/bin/env bash
# 48 GB L40S alternative; validated against gamma's submission policy.
#SBATCH --job-name=voxposer-rlbench14b
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=rlbench-qwen14b-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the 848xproject root}"
export OMP_NUM_THREADS=4
exec .venv-client/bin/python tools/run_qwen_trial.py \
  --model Qwen/Qwen2.5-Coder-14B-Instruct --workload rlbench \
  --tasks PushButton TakeLidOffSaucepan --seeds 0 1
