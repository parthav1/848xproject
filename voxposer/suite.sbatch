#!/usr/bin/env bash
#SBATCH --job-name=vox-suite
#SBATCH --partition=gamma
#SBATCH --account=gamma
#SBATCH --qos=gamma-huge-long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
# Usage: sbatch [--gres=gpu:rtxa6000:1] suite.sbatch <run_dir> [episode_list] [sim_workers]
# Set CANCEL_SIBLINGS=1 only when submitting redundant copies with the same unique job name.
# Resumable: episodes with result.json are skipped, so resubmit with the same run_dir.
# sim_workers (default 1) CoppeliaSim processes share the one vLLM server.
# LLM=none (environment): no vLLM server, for --replay episode lists (CPU-only job).
# REPO (environment): repository or worktree whose committed HEAD is run.
# LLM=qwen3coder30b / qwen32bawq: set QWEN30B_PATH or QWEN32B_PATH to use a local checkpoint.
# LLM2 (environment): a second model on the job's other GPU(s), passed to run_voxposer as --endpoint2 (verify channel iv).
# MAX_NUM_SEQS (environment): e.g. 1 = non-batched vLLM server for live LLM calls in recovery (decisions.md 22).
set -euo pipefail
if [[ ${CANCEL_SIBLINGS:-0} == 1 ]]; then
 scancel -u "$USER" -n "$SLURM_JOB_NAME" -t PENDING
 # If siblings start together, only the lowest active job id proceeds.
 first=$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t RUNNING -o %i | sort -n | head -1)
 if [[ "$first" != "$SLURM_JOB_ID" ]]; then
  echo "Sibling job $first is already running"
  exit 0
 fi
fi
REPO=${REPO:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)/voxposer}
REPO=$(realpath "$REPO")
LLM=${LLM:-qwen14b}
RUN=${1:?usage: sbatch suite.sbatch <run_dir> [episode_list]}
EPISODES=${2:-$REPO/suites/e2e_small.txt}
WORKERS=${3:-1}
VLLM=${VLLM_BIN:-$REPO/rlbench_pilot/.venv-llm/bin/vllm}
PY=${SIM_PYTHON:-$REPO/rlbench_pilot/.venv-client/bin/python}
mkdir -p "$RUN"
# Copies that start at the same moment both pass scancel: the first to create the claim dir runs.
if ! mkdir "$RUN/claim" 2>/dev/null; then
 holder=$(cat "$RUN/claim/job" 2>/dev/null || true)
 if [[ -n "$holder" ]] && squeue -h -j "$holder" -t RUNNING,COMPLETING | grep -q .; then
  echo "run dir claimed by running job $holder; exiting"; exit 0
 fi
fi
echo "$SLURM_JOB_ID" > "$RUN/claim/job"
CODE="$RUN/code_$SLURM_JOB_ID"
mkdir -p "$CODE"
# Run from a snapshot of the committed code; uncommitted changes are recorded, not used.
git -C "$REPO" archive HEAD | tar -x -C "$CODE"
{ git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --porcelain; } > "$CODE/git_state.txt"
# VoxPoser DiskCache does exists() then makedirs("cache"): parallel workers race on it (FileExistsError)
mkdir -p "$CODE/voxposer_src/cache"
cp "$EPISODES" "$RUN/episodes.txt"
gpu=$( [[ "$LLM" == none ]] && echo none || nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "$SLURM_JOB_ID $(hostname) ${CUDA_VISIBLE_DEVICES:-} $gpu cpus=$SLURM_CPUS_PER_TASK workers=$WORKERS llm=$LLM" >> "$RUN/jobs.txt"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export COPPELIASIM_ROOT=${COPPELIASIM_ROOT:-$REPO/rlbench_pilot/external/CoppeliaSim}
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
ulimit -c 0
PORT=$((21000 + SLURM_JOB_ID % 10000))
servers=()
trap 'if (( ${#servers[@]} )); then kill "${servers[@]}" 2>/dev/null || true; fi' EXIT
serve() {   # serve <llm> <port> <gpu ids, comma-separated> <log suffix>; tensor parallel = number of gpus
 local llm=$1 port=$2 gpus=$3 sfx=$4 src name dtype rev=()
 case "$llm" in
  qwen14b) src=Qwen/Qwen2.5-Coder-14B-Instruct; name=Qwen2.5-Coder-14B-Instruct; dtype=bfloat16
           rev=(--revision aedcc2d42b622764e023cf882b6652e646b95671);;
  qwen3coder30b) src=${QWEN30B_PATH:-Qwen/Qwen3-Coder-30B-A3B-Instruct}; name=Qwen3-Coder-30B-A3B-Instruct; dtype=bfloat16;;
  qwen32bawq) src=${QWEN32B_PATH:-Qwen/Qwen2.5-Coder-32B-Instruct-AWQ}; name=Qwen2.5-Coder-32B-Instruct-AWQ; dtype=float16;;  # AWQ 4-bit, fp16 activations
  *) echo "unknown LLM=$llm"; exit 1;;
 esac
 local t1=$(date +%s)
 CUDA_VISIBLE_DEVICES=$gpus "$VLLM" serve "$src" "${rev[@]}" \
  --served-model-name "$name" --dtype "$dtype" \
  --tensor-parallel-size $(( $(tr -cd , <<< "$gpus" | wc -c) + 1 )) --max-model-len 16384 --gpu-memory-utilization .90 \
  --enforce-eager ${MAX_NUM_SEQS:+--max-num-seqs "$MAX_NUM_SEQS"} \
  --host 127.0.0.1 --port "$port" > "$RUN/server_${SLURM_JOB_ID}$sfx.log" 2>&1 &
 servers+=($!)
 until curl -sf "http://127.0.0.1:$port/v1/models" > "$RUN/models_${SLURM_JOB_ID}$sfx.json"; do
  kill -0 "${servers[-1]}"
  sleep 10
 done
 echo "server $llm ready_s $(( $(date +%s) - t1 )) gpus $gpus max_num_seqs ${MAX_NUM_SEQS:-vllm_default}" >> "$RUN/jobs.txt"
 grep -m1 -o "[ ,]dtype=[a-z0-9.]*" "$RUN/server_${SLURM_JOB_ID}$sfx.log" > "$RUN/server_dtype_${SLURM_JOB_ID}$sfx.txt"
}
if [[ "$LLM" == none ]]; then
 ENDPOINT=none
else
 # all GPUs of the job serve LLM, unless LLM2 is set: then LLM gets the first GPU and LLM2 the rest
 GPUS=$CUDA_VISIBLE_DEVICES   # set by Slurm for --gres=gpu
 if [[ -n "${LLM2:-}" ]]; then
  serve "$LLM" "$PORT" "${GPUS%%,*}" ""
  serve "$LLM2" $((PORT + 1)) "${GPUS#*,}" "_2"
  EXTRA_ARGS="--endpoint2 http://127.0.0.1:$((PORT + 1))/v1"
 else
  serve "$LLM" "$PORT" "$GPUS" ""
 fi
 ENDPOINT="http://127.0.0.1:$PORT/v1"
fi
# One sim worker. Workers claim episodes with mkdir (atomic), so no episode runs twice in this job.
CLAIMS="$RUN/claims_$SLURM_JOB_ID"
mkdir -p "$CLAIMS"
run_worker() {
 local worker=$1
 grep -v '^#' "$EPISODES" | while IFS='|' read -r name args; do
  dest="$RUN/$name"
  [[ -f "$dest/result.json" ]] && continue
  mkdir "$CLAIMS/$name" 2>/dev/null || continue
  rm -rf "$dest"; mkdir -p "$dest"
  eval "extra=($args)"
  started=$(date +%s.%N)
  set +e
  # explicit display numbers per job and worker: parallel `xvfb-run -a` can race for the same one
  timeout 900 xvfb-run -a -n $((1000 + (SLURM_JOB_ID % 1000) * 8 + worker)) -s '-screen 0 1280x1024x24' \
   "$PY" -u "$CODE/run_voxposer.py" "${extra[@]}" \
   --endpoint "$ENDPOINT" ${EXTRA_ARGS:-} --output "$dest" > "$dest/program.log" 2>&1 < /dev/null
  code=$?
  set -e
  echo "$code" > "$dest/exit_code.txt"
  echo "$(date +%s.%N) - $started" | bc > "$dest/wall_s.txt"
  echo "$SLURM_JOB_ID $worker $started" > "$dest/job_id.txt"
 done
}
workers=()
for worker in $(seq 1 "$WORKERS"); do
 run_worker "$worker" &
 workers+=($!)
done
wait "${workers[@]}"  # not a bare wait: that would also wait for the vLLM server
"$PY" "$CODE/summarize_runs.py" "$RUN" > "$RUN/summary.txt"
