#!/usr/bin/env bash
# Run from the 848x project root; one unchanged Goal task per GPU.
#SBATCH --job-name=score-qwen
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0,1,3,5,8
#SBATCH --output=runs/score-qwen-%A_%a.log
set -euo pipefail
project=${SLURM_SUBMIT_DIR:?Run sbatch in the project root}
export SPARK_SCORE_OUTPUT_DIR=${SPARK_SCORE_OUTPUT_DIR:-$project/results/score-improvement/native-qwen}
if [[ $SPARK_SCORE_OUTPUT_DIR != /* ]]; then SPARK_SCORE_OUTPUT_DIR=$project/$SPARK_SCORE_OUTPUT_DIR; fi
task=${SPARK_NATIVE_TASK_ID:-${SLURM_ARRAY_TASK_ID:?Select a task index}}
checkout=$project/.cache/spark-score-141
deps=$project/.cache/spark-upstream/third_party
model=MIRALABS/Qwen3.8-27B-W4A16-AutoRound
pin=a6754efcde1ea362616353759f0c97507775a5a9
requested=$task
candidates=("$task")
if [[ ${SPARK_DRAIN_SCORE_TASKS:-0} == 1 && ${SPARK_USE_RUNNING_QWEN:-0} != 1 ]]; then
    candidates+=(0 1 3 5 8)
fi
claimed=0
for task in "${candidates[@]}"; do
    out=$SPARK_SCORE_OUTPUT_DIR/task$task
    mkdir -p "$out"
    exec {lock}>"$out/run.lock"
    if flock -n "$lock" && { [[ ! -s "$out/goal.json" ]] || [[ ${#candidates[@]} == 1 ]]; }; then
        claimed=1
        break
    fi
    exec {lock}>&-
done
if [[ $claimed != 1 ]]; then
    echo "No outstanding unclaimed tasks for worker $requested"
    exit 0
fi
validate_rollout() {
    python3 - "$out/goal.json" "$task" <<'PY'
import json
import sys
from pathlib import Path

score = json.loads(Path(sys.argv[1]).read_text())
assert (score["suite"], score["trial_offset"], score["num_trials"]) == ("goal", 25, 25)
task_result, = score["perturbations"]["task"]["task_details"]
assert task_result["task_id"] == int(sys.argv[2])
assert [row["trial"] for row in task_result["trial_meta"]] == list(range(25))
assert len(task_result["trials"]) == 25 and all(type(win) is bool for win in task_result["trials"])
assert task_result["trials"] == [row["success"] for row in task_result["trial_meta"]]
print(f"Official states 25–49: {sum(task_result['trials'])}/25 for task {task_result['task_id']}")
PY
}
if [[ -s "$out/goal.json" ]]; then
    validate_rollout
    echo "Completed task $task exists at $out"
    exit 0
fi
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
model_list="$node_tmp/models-$task.json"
server=$project/.envs/score-qwen-server/bin/python
sim=$project/.cache/spark-simenv/bin/python
cd "$checkout"
printf '%s\n' "$SLURM_JOB_ID" > "$out/slurm_job.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$out/gpu.csv"
if [[ ${SPARK_USE_RUNNING_QWEN:-0} != 1 ]]; then
    gpu_uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)
    # Slurm grants exclusive access to this physical GPU. Reuse its local
    # compiler cache on the next allocation without sharing writers across GPUs.
    kernel_cache=${TMPDIR:-/tmp}/spark-score-cache-${UID}/$gpu_uuid-vllm0300-$pin
    mkdir -p -m 700 "$kernel_cache"
    export VLLM_CACHE_ROOT=$kernel_cache/vllm TRITON_CACHE_DIR=$kernel_cache/triton TORCHINDUCTOR_CACHE_DIR=$kernel_cache/inductor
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
    if curl --max-time 3 -fs "$OPENAI_BASE_URL/models" > "$model_list" &&
       "$sim" -c 'import json, sys; assert sys.argv[2] in [m["id"] for m in json.load(open(sys.argv[1]))["data"]]' "$model_list" "$model"; then
        cp "$model_list" "$out/served-model.json"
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
"$sim" "$project/spark/scripts/checkpoint_native_trials.py" --suite goal --perturbation task --num-trials 25 \
    --only-task-id "$task" --trial-offset 25 --no-bddl-hints --adaptive-prompts \
    --wrist-verify --relation-bind --post-conditions --verify-placed-mode original \
    --push-servo --iou-dedupe --output-dir "$out" 2>&1 | tee "$out/simulator-$SLURM_JOB_ID.log"
validate_rollout
if [[ ${SPARK_DRAIN_SCORE_TASKS:-0} == 1 && -n ${server_pid:-} ]]; then
    for candidate in 0 1 3 5 8; do
        if [[ $candidate != "$task" && ! -s "$SPARK_SCORE_OUTPUT_DIR/task$candidate/goal.json" ]]; then
            SPARK_NATIVE_TASK_ID=$candidate SPARK_USE_RUNNING_QWEN=1 \
                bash "$project/spark/slurm/score_native_qwen.sbatch"
        fi
    done
fi
