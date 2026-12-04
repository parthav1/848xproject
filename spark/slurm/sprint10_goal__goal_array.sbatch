#!/usr/bin/env bash
#SBATCH --job-name=spark-sp10-goal
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:35:00
#SBATCH --array=0-9%4
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/sprint10_goal/logs/goal-%A_%a.log
set -euo pipefail

export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export UV_CACHE_DIR=/tmp/spark_uv_${USER}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$UV_CACHE_DIR"

cd /fs/gamma-projects/FFD3D/Junhui/spark_research
PORT=$((8000 + SLURM_ARRAY_TASK_ID))
export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"

VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.62 MAX_SEQS=4 PORT=$PORT bash scripts/serve_planner.sh > runs/sprint10_goal/logs/vllm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$UV_CACHE_DIR"' EXIT

for _ in $(seq 90); do
  curl -sf --max-time 5 "http://127.0.0.1:${PORT}/v1/models" | grep -qF 'Qwen3.8-27B' && break
  sleep 5
done

# Run official Strict item from repro/libero_pro_strict_items.txt: goal task <id> 0 5 wvrb_ph_rgs_pc_mf
SPARK_TRACE=1 SPARK_TRACE_FRAMES=4 bash scripts/run_item.sh results/sprint10_goal goal task "$SLURM_ARRAY_TASK_ID" 0 5 wvrb_ph_rgs_pc_mf
echo "TASK_${SLURM_ARRAY_TASK_ID}_DONE"
