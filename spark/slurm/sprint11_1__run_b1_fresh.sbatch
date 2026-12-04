#!/usr/bin/env bash
#SBATCH --job-name=sp111-b1
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/sprint11_1/logs/b1-%j.log
set -euo pipefail

export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export UV_CACHE_DIR=/tmp/spark_uv_${USER}_${SLURM_JOB_ID}
mkdir -p "$UV_CACHE_DIR"

cd /fs/gamma-projects/FFD3D/Junhui/spark_research
PORT=8299
export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"

VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.62 MAX_SEQS=4 PORT=$PORT bash scripts/serve_planner.sh > "runs/sprint11_1/logs/vllm-b1-${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$UV_CACHE_DIR"' EXIT

for _ in $(seq 90); do
  curl -sf --max-time 5 "http://127.0.0.1:${PORT}/v1/models" | grep -qF 'Qwen3.8-27B' && break
  sleep 5
done

source scripts/env.sh
export SPARK_NO_ORACLE=1
unset SPARK_ORACLE_RETRY || true
PYTHONPATH=.:src:$PYTHONPATH python runs/sprint11_1/run_b1_fresh.py results/sprint11_1_fresh_eval
echo "B1_FRESH_DONE"
