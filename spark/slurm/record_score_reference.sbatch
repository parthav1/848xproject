#!/usr/bin/env bash
# Record preset official state 25 on tasks 2 and 4 with a single local Qwen server.
#SBATCH --job-name=score-compare
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:35:00
#SBATCH --output=runs/score-compare-%j.log
set -euo pipefail
project=${SLURM_SUBMIT_DIR:?Run sbatch in the project root}
checkout=$project/.cache/spark-score-141
deps=$project/.cache/spark-upstream/third_party
model=MIRALABS/Qwen3.8-27B-W4A16-AutoRound
pin=a6754efcde1ea362616353759f0c97507775a5a9
out=$project/results/score-improvement/matched-state25
mkdir -p "$out"
exec {lock}>"$out/run.lock"
flock -n "$lock" || { echo "Reference capture is already running" >&2; exit 2; }
export SCORE_MODEL_REVISION="$pin"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export SPARK_NO_ORACLE=1 SPARK_PHRASES_V2=1 SPARK_PICK_REGROUND_GATE_M=0.05
export SPARK_MOTION_FIX=1 SPARK_FAST_CLOSE=0 SPARK_IGNORE_DONE=1
unset SPARK_ORACLE_RETRY SPARK_PICK_REGROUND SPARK_SKILLSET SPARK_PICK_INSTANCE_CHECK SPARK_PROMPT
export SPARK_LLM_BACKEND=openai SPARK_LLM_MODEL=$model OPENAI_API_KEY=EMPTY
export QWEN_REVISION=$pin
# A loopback-only endpoint leaves external API credits unused.
port=$((15000 + (SLURM_JOB_ID % 35000)))
export OPENAI_BASE_URL=http://127.0.0.1:$port/v1
export LIBERO_CONFIG_PATH=$project/.cache/spark-upstream/.libero
export SAM3_CKPT_REVISION=3c879f39826c281e95690f02c7821c4de09afae7
export NUMBA_CACHE_DIR=$project/.cache/numba-spark MPLCONFIGDIR=$project/.cache/mpl-spark
export HF_HUB_CACHE=$project/../ppoudel1/huggingface_cache/hub
node_tmp=${TMPDIR:-/tmp}/spark-score-${SLURM_JOB_ID}
mkdir -p "$node_tmp"
export VLLM_CACHE_ROOT=$node_tmp/vllm TRITON_CACHE_DIR=$node_tmp/triton TORCHINDUCTOR_CACHE_DIR=$node_tmp/inductor
server=$project/.envs/score-qwen-server/bin/python
sim=$project/.cache/spark-simenv/bin/python
cd "$checkout"
printf '%s\n' "$SLURM_JOB_ID" > "$out/slurm_job.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$out/gpu.csv"
if [[ ${SPARK_USE_RUNNING_QWEN:-0} != 1 ]]; then
    env PYTHONPATH= HF_HUB_CACHE="$project/.cache/huggingface/hub" VLLM_USE_FLASHINFER_SAMPLER=0 \
    "$server" -m vllm.entrypoints.openai.api_server \
    --model "$model" --revision "$pin" --tokenizer-revision "$pin" --served-model-name "$model" \
    --host 127.0.0.1 --port "$port" --max-model-len 32768 --max-num-seqs 4 \
    --gpu-memory-utilization 0.62 --limit-mm-per-prompt '{"image": 4}' \
    --default-chat-template-kwargs '{"enable_thinking": false}' >"$out/server-$SLURM_JOB_ID.log" 2>&1 &
    server_pid=$!
    trap 'kill "$server_pid" 2>/dev/null || true' EXIT
fi
ready=0
for ((attempt=0; attempt<300; attempt++)); do
    if curl --max-time 3 -fs "$OPENAI_BASE_URL/models" > "$node_tmp/models.json" &&
       "$sim" -c 'import json, sys; assert sys.argv[2] in [m["id"] for m in json.load(open(sys.argv[1]))["data"]]' "$node_tmp/models.json" "$model"; then
        cp "$node_tmp/models.json" "$out/served-model.json"
        ready=1
        break
    fi
    [[ -z ${server_pid:-} ]] || kill -0 "$server_pid" 2>/dev/null || break
    sleep 5
done
if [[ $ready != 1 ]]; then
    [[ -z ${server_pid:-} ]] || tail -45 "$out/server-$SLURM_JOB_ID.log" >&2
    exit 1
fi
export PYTHONPATH="$checkout/src:$deps/sam3:$deps/LIBERO"
for task in 2 4; do
    dest="$out/task$task"
    if [[ -s "$dest/reference.json" && -s "$dest/goal.json" ]]; then
        continue
    fi
    mkdir -p "$dest"
    "$sim" "$project/spark/scripts/record_qwen_reference.py" --suite goal --perturbation task \
        --num-trials 1 --only-task-id "$task" --trial-offset 25 --no-bddl-hints --adaptive-prompts \
        --wrist-verify --relation-bind --post-conditions --verify-placed-mode original \
        --push-servo --iou-dedupe --trace-dir "$dest/trace" --trace-frames 2 \
        --output-dir "$dest" 2>&1 | tee "$dest/simulator-$SLURM_JOB_ID.log"
done
