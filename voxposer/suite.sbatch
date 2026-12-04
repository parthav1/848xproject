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
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/slurm/%x-%j.log
# Usage: sbatch [--gres=gpu:rtxa6000:1] suite.sbatch <run_dir> [episode_list] [sim_workers]
# Same job submitted on several GPU types: the first to start cancels the pending copies.
# Resumable: episodes with result.json are skipped, so resubmit with the same run_dir.
# sim_workers (default 1) CoppeliaSim processes share the one vLLM server.
# LLM=none (environment): no vLLM server, for --replay episode lists (CPU-only job).
# REPO (environment): repository or worktree whose committed HEAD is run.
# LLM=qwen3coder30b / qwen32bawq: weights staged to node-local /scratch1 per job; give 2 x L40S/A6000 or 1 B200 for the 30B.
# LLM2 (environment): a second model on the job's other GPU(s), passed to run_voxposer as --endpoint2 (verify channel iv).
# MAX_NUM_SEQS (environment): e.g. 1 = non-batched vLLM server for live LLM calls in recovery (decisions.md 22).
scancel -u "$USER" -n "$SLURM_JOB_NAME" -t PENDING
set -euo pipefail
# Siblings that start at the same moment all pass scancel (and could all pass a stale claim below):
# only the lowest running job id of this name continues.
first=$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t RUNNING -o %i | sort -n | head -1)
if [[ "$first" != "$SLURM_JOB_ID" ]]; then echo "sibling job $first of this name is running; exiting"; exit 0; fi
REPO=${REPO:-/fs/gamma-projects/FFD3D/Junhui/vox_research}
LLM=${LLM:-qwen14b}
RUN=${1:?usage: sbatch suite.sbatch <run_dir> [episode_list]}
EPISODES=${2:-$REPO/suites/e2e_small.txt}
WORKERS=${3:-1}
SERVE=/fs/gamma-projects/FFD3D/Junhui/vllm/.pixi/envs/default/bin
PY=/fs/gamma-projects/FFD3D/Junhui/.pixi/envs/default/bin/python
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
export HF_HOME=/fs/nexus-projects/AD_dashrecon/world-model-phucnda-wm/robotics_dynamic_checkin/model_cache  # existing cache, read-only
export HF_HUB_OFFLINE=1
export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
export PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
ulimit -c 0
PORT=$((21000 + SLURM_JOB_ID % 10000))
# Weights: 14B from the HF cache; the others are copied from nexusgamma00:/scratch1/YOUR_USERNAME/models to node-local
# /scratch1 for this job only and deleted at exit (shared /fs/gamma-projects holds no weights).
STAGE=/scratch1/YOUR_USERNAME/vox_models_$SLURM_JOB_ID
KEY=/fs/nexus-projects/AD_dashrecon/world-model-phucnda-wm/waymo_setup_20261027/access/id_ed25519
servers=()
trap 'kill "${servers[@]}" 2>/dev/null || true; rm -rf "$STAGE"' EXIT
serve() {   # serve <llm> <port> <gpu ids, comma-separated> <log suffix>; tensor parallel = number of gpus
 local llm=$1 port=$2 gpus=$3 sfx=$4 src name dtype rev=()
 case "$llm" in
  qwen14b) src=Qwen/Qwen2.5-Coder-14B-Instruct; name=Qwen2.5-Coder-14B-Instruct; dtype=bfloat16
           rev=(--revision aedcc2d42b622764e023cf882b6652e646b95671);;
  qwen3coder30b) src=Qwen3-Coder-30B-A3B-Instruct; name=Qwen3-Coder-30B-A3B-Instruct; dtype=bfloat16;;
  qwen32bawq) src=Qwen2.5-Coder-32B-Instruct-AWQ; name=Qwen2.5-Coder-32B-Instruct-AWQ; dtype=float16;;  # AWQ 4-bit, fp16 activations
  *) echo "unknown LLM=$llm"; exit 1;;
 esac
 if [[ "$llm" != qwen14b ]]; then
  mkdir -p "$STAGE"
  local t0=$(date +%s) f
  for f in "$src" "$src.revision"; do
   rsync -a -e "ssh -i $KEY -o BatchMode=yes -o StrictHostKeyChecking=no" "nexusgamma00:/scratch1/YOUR_USERNAME/models/$f" "$STAGE/"
  done
  echo "staged $src rev $(cat "$STAGE/$src.revision") to node-local $STAGE in $(( $(date +%s) - t0 )) s" >> "$RUN/jobs.txt"
  src="$STAGE/$src"
 fi
 local t1=$(date +%s)
 CUDA_VISIBLE_DEVICES=$gpus "$SERVE/vllm" serve "$src" "${rev[@]}" \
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
