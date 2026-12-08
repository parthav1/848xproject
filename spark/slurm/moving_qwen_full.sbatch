#!/usr/bin/env bash
#SBATCH --job-name=moving-qwen
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=runs/moving-destination/qwen-%A_%a.log
set -euo pipefail
project=${SLURM_SUBMIT_DIR:?submit from the moving-destination checkout}
base=${SPARK_MOVING_RUNTIME:-$project/../848x}
task=${SLURM_ARRAY_TASK_ID:?this worker requires a manifest pair}
source "$base/.cache/spark-avoidance-env.sh"
model=MIRALABS/Qwen3.8-27B-W4A16-AutoRound
export QWEN_REVISION=a6754efcde1ea362616353759f0c97507775a5a9
export SPARK_LLM_BACKEND=openai SPARK_LLM_MODEL="$model" OPENAI_API_KEY=EMPTY
export SPARK_NO_ORACLE=1 SPARK_REQUIRE_PLANNER=1 SPARK_FOLLOW_RETARGET=1 SPARK_IGNORE_DONE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset SPARK_FRONTIER_BUDGET
port=$((15000 + SLURM_JOB_ID % 35000))
export OPENAI_BASE_URL=http://127.0.0.1:$port/v1
cd "$project"
sha256sum --quiet -c results/moving-destination/frozen-source.sha256
out=$project/results/moving-destination/qwen-full/runtime/task$task
mkdir -p "$out"
printf '%s\n' "$SLURM_JOB_ID" > "$out/job-id.txt"
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv > "$out/gpu.csv"
gpu_uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)
kernel_cache=${TMPDIR:-/tmp}/spark-score-cache-${UID}/$gpu_uuid-vllm0300-$QWEN_REVISION
mkdir -p -m 700 "$kernel_cache"
export VLLM_CACHE_ROOT=$kernel_cache/vllm TRITON_CACHE_DIR=$kernel_cache/triton TORCHINDUCTOR_CACHE_DIR=$kernel_cache/inductor
runtime=$(mktemp -d "${TMPDIR:-/tmp}/moving-qwen-src-XXXXXXXX")
cp -a "$base/.cache/spark-score-141/src" "$runtime/src"
cp -a "$project/spark/src/." "$runtime/src/"
server="$base/.envs/score-qwen-server/bin/python"
env PYTHONPATH= HF_HUB_CACHE="$base/.cache/huggingface/hub" VLLM_USE_FLASHINFER_SAMPLER=0 \
    "$server" -m vllm.entrypoints.openai.api_server \
    --model "$model" --revision "$QWEN_REVISION" --tokenizer-revision "$QWEN_REVISION" --served-model-name "$model" \
    --host 127.0.0.1 --port "$port" --max-model-len 32768 --max-num-seqs 4 --gpu-memory-utilization .62 \
    --limit-mm-per-prompt '{"image":4}' --default-chat-template-kwargs '{"enable_thinking":false}' \
    > "$out/server-$SLURM_JOB_ID.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
ready=0
for ((attempt=0; attempt<240; attempt++)); do
    if curl -fs --max-time 3 "$OPENAI_BASE_URL/models" > "$runtime/models.json" &&
       python -c 'import json,sys; assert sys.argv[1] in [m["id"] for m in json.load(open(sys.argv[2]))["data"]]' "$model" "$runtime/models.json"; then
        cp "$runtime/models.json" "$out/served-model.json"
        ready=1
        break
    fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 5
done
if [[ $ready != 1 ]]; then tail -40 "$out/server-$SLURM_JOB_ID.log"; exit 1; fi
export PYTHONPATH="$runtime/src:$base/.cache/spark-upstream/third_party/sam3:$base/.cache/spark-upstream/third_party/LIBERO"
python -u spark/scripts/moving_qwen_full.py --pair-index "$task"
