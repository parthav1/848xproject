#!/bin/bash
# usage: run_batch.sh <programs_dir> <run_dir> [workers=4]
# Builds the banks, then submits the same CPU job (name fs2-<basename run_dir>) to several partitions; suite.sbatch
# cancels its pending siblings once one starts. Replays all 12 instances with main's run_voxposer.py via
# vox_research/suite.sbatch (LLM=none, no GPU, no LLM server). Then: python3 scripts/collect.py <run_dir>
set -euo pipefail
W=/fs/gamma-projects/FFD3D/Junhui/final_sprint_20261204/exp2_planner
PROG=$(realpath "$1"); RUN=$(realpath -m "$2"); WORKERS=${3:-4}
python3 "$W/scripts/build_run.py" "$PROG" "$RUN"
mkdir -p "$W/slurm"
C=(--job-name="fs2-$(basename "$RUN")" --cpus-per-task=$((2*WORKERS)) --mem=48G --time=00:30:00 --mail-type=NONE
   --output="$W/slurm/%x-%j.log" --export=ALL,LLM=none --gres=none)
for P in "--partition=gamma --account=gamma --qos=high" "--partition=scavenger --account=scavenger --qos=scavenger" \
         "--partition=tron --account=nexus --qos=default" "--partition=gamma --account=gamma --qos=gamma-huge-long"; do
  X=(); [[ $P == *tron* ]] && X=(--cpus-per-task=4 --mem=32G)   # tron default QOS: max 4 CPUs per job
  sbatch --test-only $P "${C[@]}" "${X[@]}" /fs/gamma-projects/FFD3D/Junhui/vox_research/suite.sbatch "$RUN" "$RUN.episodes.txt" "$WORKERS"
  sbatch $P "${C[@]}" "${X[@]}" /fs/gamma-projects/FFD3D/Junhui/vox_research/suite.sbatch "$RUN" "$RUN.episodes.txt" "$WORKERS"
done
