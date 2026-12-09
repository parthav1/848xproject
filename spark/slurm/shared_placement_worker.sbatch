#!/usr/bin/env bash
#SBATCH --job-name=h-placement-sim
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:15:00
#SBATCH --output=runs/placement/shared-%A_%a.log
set -euo pipefail
project=${SLURM_SUBMIT_DIR:?submit from the geometry evaluation checkout}
base=${PLACEMENT_BASE_RUNTIME:-$project/../848x}
suite=${1:?use pilot or official}
service=${2:?pass Slurm ID of serve_placement.sbatch}
[[ "$service" =~ ^[0-9]+$ ]] || exit 2
relay="$project/runs/placement/shared-$service"
worker=${SLURM_ARRAY_TASK_ID:?submit as an array}
case "$suite" in
  pilot)
    index=$worker
    export OFF=0 N=1 OUT_ROOT="$project/results/placement_shared_pilot/$service"
    ;;
  official)
    index=$worker
    export OFF=25 N=25 OUT_ROOT="$project/results/placement_eval"
    ;;
  *) exit 2 ;;
esac
if (( index < 20 )); then phase=baseline; arm_index=$index
elif (( index < 26 )); then phase=placement; arm_index=$((index - 20))
elif (( index < 42 )); then phase=dynamic; arm_index=$((index - 26))
else exit 2; fi
base=$(realpath "$base")
export SPARK_RUNTIME="$base/.cache/spark-score-141"
source "$base/.cache/spark-avoidance-env.sh"
model=MIRALABS/Qwen3.8-27B-W4A16-AutoRound
export QWEN_REVISION=a6754efcde1ea362616353759f0c97507775a5a9
export SPARK_LLM_MODEL="$model" SPARK_LLM_BACKEND=openai
export OPENAI_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
export SPARK_NO_ORACLE=1 SPARK_REQUIRE_PLANNER=1 SPARK_FAST_CLOSE=0 SPARK_IGNORE_DONE=1
unset SPARK_ORACLE_RETRY SPARK_PICK_REGROUND SPARK_SKILLSET SPARK_PICK_INSTANCE_CHECK SPARK_PROMPT SPARK_FOLLOW_RETARGET
port=$((15000 + SLURM_JOB_ID % 35000))
export OPENAI_BASE_URL=http://127.0.0.1:$port/v1
export SPARK_PLACEMENT_TRACE_STATE=$OFF
cd "$project"
sha256sum --quiet -c results/placement_eval/source.sha256
work=$(mktemp -d "${TMPDIR:-/tmp}/h-placement-XXXXXXXX")
export SPARK_PLACEMENT_FINGERPRINT=$(sha256sum results/placement_eval/source.sha256 | cut -d' ' -f1)
SLURM_ARRAY_TASK_ID=$arm_index DRY_RUN=1 bash spark/slurm/placement_eval.sbatch "$phase" > "$work/flags"
mapfile -t flags < "$work/flags"
out=''
for ((i=0; i<${#flags[@]}; i++)); do
  if [[ ${flags[i]} == --output-dir ]]; then out=${flags[i+1]}; break; fi
done
[[ "$out" == "$OUT_ROOT/"* ]] || { echo "Unexpected evaluation output directory $out" >&2; exit 1; }
mkdir -p "$out"
exec {lock}>"$out/run.lock"
flock -n "$lock" || { echo "Another worker is running $out" >&2; exit 1; }
if [[ -f "$out/source-id.txt" && "$(cat "$out/source-id.txt")" != "$SPARK_PLACEMENT_FINGERPRINT" ]]; then
  echo "Cannot reuse output with a different simulator source" >&2; exit 1
fi
if [[ -f "$out/arguments.txt" ]]; then cmp "$work/flags" "$out/arguments.txt"; fi
cp "$work/flags" "$out/arguments.txt"
printf '%s\n' "$SPARK_PLACEMENT_FINGERPRINT" > "$out/source-id.txt"
if [[ -s "$out/goal.json" ]]; then echo "Previously completed $out"; exit 0; fi
case "$out" in
  */task2|*/task6|*/task9) flags+=(--trace-dir "$out/trace" --trace-frames 5) ;;
esac
cp -a "$SPARK_RUNTIME/src" "$work/src"
cp -a "$project/spark/src/." "$work/src/"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$out/gpu.csv"
for ((i=0;i<200;i++)); do
  [[ ! -e "$relay/closed" ]] || { echo "Planner service exited" >&2; exit 1; }
  [[ ! -s "$relay/ready.json" || ! -s "$relay/endpoint.json" ]] || break
  sleep 4
done
[[ -s "$relay/ready.json" && -s "$relay/endpoint.json" && $(cat "$relay/revision.txt") == "$QWEN_REVISION" ]] || { echo "Pinned shared planner did not start" >&2; exit 1; }
cp "$relay/gpu.csv" "$out/server-gpu-$SLURM_JOB_ID.csv"
cp "$relay/host.txt" "$out/server-host-$SLURM_JOB_ID.txt"
printf '%s\n' "$service" > "$out/server-id-$SLURM_JOB_ID.txt"
python -u spark/scripts/shared_placement_planner.py proxy "$relay" "$port" > "$out/relay-$SLURM_JOB_ID.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
ready=0
for ((i=0; i<8; i++)); do
  if curl -fs --max-time 3 "$OPENAI_BASE_URL/models" > "$work/models.json" && python -c 'import json,sys; assert sys.argv[1] in [x["id"] for x in json.load(open(sys.argv[2]))["data"]]' "$model" "$work/models.json"; then ready=1; break; fi
  kill -0 "$pid" 2>/dev/null || break
  sleep 5
done
if (( ! ready )); then tail -30 "$out/relay-$SLURM_JOB_ID.log"; exit 1; fi
cp "$work/models.json" "$out/served-model.json"
deps="$base/.cache/spark-upstream/third_party"
export PYTHONPATH="$work/src:$deps/sam3:$deps/LIBERO"
cd "$SPARK_RUNTIME"
python -u "$project/spark/scripts/checkpoint_placement_trials.py" "${flags[@]}" 2>&1 | tee "$out/run-$SLURM_JOB_ID.log"
python - "$out/goal.json" "$N" <<'PY'
import json, sys
from pathlib import Path
report=json.loads(Path(sys.argv[1]).read_text())
task,=report['perturbations']['task']['task_details']
assert len(task['trial_meta'])==int(sys.argv[2])
assert task['trials']==[t['success'] for t in task['trial_meta']]
for t in task['trial_meta']:
    error = t.get('error', '')
    assert not error or 'terminated episode' in error, (t['trial'], error)
    assert 'terminal_state' in t and len(t['official_reset_sha256']) == 64
print('Verified terminal results:',sum(task['trials']),'/',len(task['trials']))
PY
