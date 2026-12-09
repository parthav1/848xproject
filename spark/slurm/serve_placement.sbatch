#!/usr/bin/env bash
#SBATCH --job-name=h-qwen-service
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=runs/placement/shared-server-%j.log
set -euo pipefail
umask 077
project=${SLURM_SUBMIT_DIR:?}
base=$(realpath "${PLACEMENT_BASE_RUNTIME:-$project/../848x}")
cd "$project"
sha256sum --quiet -c results/placement_eval/source.sha256
root="$project/runs/placement/shared-$SLURM_JOB_ID"
mkdir -m 700 "$root"
source "$base/.cache/spark-avoidance-env.sh"
export SPARK_LLM_MODEL=MIRALABS/Qwen3.8-27B-W4A16-AutoRound
export QWEN_REVISION=a6754efcde1ea362616353759f0c97507775a5a9
port=$((15000 + SLURM_JOB_ID % 35000))
export VLLM_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$root/gpu.csv"
hostname > "$root/host.txt"
printf '%s\n' "$QWEN_REVISION" > "$root/revision.txt"
cache=${TMPDIR:-/tmp}/spark-score-cache-${UID}/$gpu-vllm0300-$QWEN_REVISION
mkdir -p -m 700 "$cache"
export VLLM_CACHE_ROOT="$cache/vllm" TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
env PYTHONPATH= HF_HUB_CACHE="$base/.cache/huggingface/hub" VLLM_USE_FLASHINFER_SAMPLER=0 \
  "$base/.envs/score-qwen-server/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$SPARK_LLM_MODEL" --revision "$QWEN_REVISION" --tokenizer-revision "$QWEN_REVISION" \
  --served-model-name "$SPARK_LLM_MODEL" --host 127.0.0.1 --port "$port" --max-model-len 32768 \
  --max-num-seqs 4 --gpu-memory-utilization 0.62 --limit-mm-per-prompt '{"image":4}' \
  --default-chat-template-kwargs '{"enable_thinking":false}' > "$root/vllm.log" 2>&1 &
pid=$!
tls_pid=
trap 'touch "$root/closed"; kill "$pid" ${tls_pid:+"$tls_pid"} 2>/dev/null || true' EXIT
# /health is unauthenticated and loopback-only; the relay validates the exact model.
for ((i=0;i<220;i++)); do
  if curl --silent --fail --max-time 3 "http://127.0.0.1:$port/health" >/dev/null; then break; fi
  kill -0 "$pid" || { tail -30 "$root/vllm.log"; exit 1; }
  sleep 4
done
python -u spark/scripts/shared_placement_planner.py secure "$root" "$((port+8000))" > "$root/tls.log" 2>&1 &
tls_pid=$!
python -u spark/scripts/shared_placement_planner.py serve "$root" "$port" --idle-seconds "${PLACEMENT_SERVER_IDLE_SECONDS:-1200}"
