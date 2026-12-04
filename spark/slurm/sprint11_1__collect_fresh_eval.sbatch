#!/usr/bin/env bash
#SBATCH --job-name=sp111-fresh
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --array=1,2,3,4,6,8,9%4
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/sprint11_1/logs/fresh-%A_%a.log
set -euo pipefail

export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export UV_CACHE_DIR=/tmp/spark_uv_${USER}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
mkdir -p "$UV_CACHE_DIR"

cd /fs/gamma-projects/FFD3D/Junhui/spark_research
PORT=$((8200 + SLURM_ARRAY_TASK_ID))
export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"

VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.62 MAX_SEQS=4 PORT=$PORT bash scripts/serve_planner.sh > "runs/sprint11_1/logs/vllm-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; rm -rf "$UV_CACHE_DIR"' EXIT

for _ in $(seq 90); do
  curl -sf --max-time 5 "http://127.0.0.1:${PORT}/v1/models" | grep -qF 'Qwen3.8-27B' && break
  sleep 5
done

source scripts/env.sh
export SPARK_NO_ORACLE=1
unset SPARK_ORACLE_RETRY SPARK_PICK_REGROUND SPARK_SKILLSET SPARK_PICK_INSTANCE_CHECK SPARK_PROMPT || true
export SPARK_PHRASES_V2=1
export SPARK_PICK_REGROUND_GATE_M=0.05
export SPARK_MOTION_FIX=1

python runs/sprint11_1/log_verify_obs_v2.py \
  --suite goal --perturbation task --num-trials 3 \
  --only-task-id "$SLURM_ARRAY_TASK_ID" --trial-offset 5 \
  --no-bddl-hints --adaptive-prompts --wrist-verify --relation-bind --post-conditions \
  --output-dir "results/sprint11_1_fresh_eval/task_${SLURM_ARRAY_TASK_ID}"

echo "FRESH_TASK_${SLURM_ARRAY_TASK_ID}_DONE"
