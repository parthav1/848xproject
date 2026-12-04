#!/usr/bin/env bash
#SBATCH --job-name=spark-repro
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:2
#SBATCH --exclude=gammagpu22
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/spark-%j.log
set -euo pipefail

export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export UV_CACHE_DIR=/tmp/spark_uv_${USER}_${SLURM_JOB_ID}
mkdir -p "$UV_CACHE_DIR"

cd /fs/gamma-projects/FFD3D/Junhui/spark_research

echo '=== GPU info ==='
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo '=== Start vLLM planner on GPU 0 ==='
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.82 bash scripts/serve_planner.sh > runs/slurm/vllm-${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$UV_CACHE_DIR"' EXIT

echo '=== Run smoke.sh on GPU 1 ==='
CUDA_VISIBLE_DEVICES=1 bash scripts/smoke.sh out/smoke

echo '=== Run official LIBERO-PRO example (object, position, task 1, states 0..4) on GPU 1 ==='
CUDA_VISIBLE_DEVICES=1 bash scripts/run_item.sh results/one object position 1 0 5 wvrb_or_ph_rgs

source scripts/env.sh
python -m spark_bench.summarize results/one --cells
echo 'SPARK_REPRO_DONE'
