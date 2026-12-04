#!/usr/bin/env bash
#SBATCH --job-name=spark-cp2
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/cp2-%j.log
set -euo pipefail

export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export UV_CACHE_DIR=/tmp/spark_uv_${USER}_${SLURM_JOB_ID}
mkdir -p "$UV_CACHE_DIR"

cd /fs/gamma-projects/FFD3D/Junhui/spark_research
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.62 MAX_SEQS=4 bash scripts/serve_planner.sh > runs/slurm/vllm-cp2-${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$UV_CACHE_DIR"' EXIT

for _ in $(seq 60); do
  curl -sf --max-time 5 http://127.0.0.1:8000/v1/models | grep -qF 'Qwen3.8-27B' && break
  sleep 5
done

rm -rf results/sprint10_cp2
SPARK_TRACE=1 SPARK_TRACE_FRAMES=2 bash scripts/run_item.sh results/sprint10_cp2 object position 1 0 1 wvrb_ph_rgs_pc_mf
echo 'CP2_DONE'
