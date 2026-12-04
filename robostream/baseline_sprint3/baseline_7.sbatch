#!/usr/bin/env bash
#SBATCH --job-name=rs-base
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=0-6%4
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/robostream_research/runs/slurm/base-%A_%a.log
set -euo pipefail
export PATH=/fs/gamma-projects/FFD3D/Junhui/miniconda3/bin:$PATH
export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
export LD_LIBRARY_PATH=$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
cd /fs/gamma-projects/FFD3D/Junhui/robostream_research

tasks=(
  stack_three_colors
  cover_bottom_block_with_box
  cover_bottom_block_with_box
  cover_top_block_with_box
  cover_top_block_with_box
  place_blocks_in_two_containers_hard
  place_blocks_in_two_containers_hard
)
seeds=(2 1 2 1 2 1 2)
task=${tasks[$SLURM_ARRAY_TASK_ID]}
seed=${seeds[$SLURM_ARRAY_TASK_ID]}
run_id="${task}_s${seed}"
run_dir="/fs/gamma-projects/FFD3D/Junhui/robostream_research/runs/baseline_8663784/${run_id}"
mkdir -p "$run_dir"

xvfb-run -a -s '-screen 0 1280x1024x24' ./run_rlbench_generic.sh \
  --mode control_record \
  --conda-env robostream \
  --config "configs/rlbench/long_horizon/${task}.json" \
  --vlm-backend qwen \
  --vlm-model Qwen/Qwen3-VL-8B-Instruct \
  --set "ROBOSTREAM_RANDOM_SEED=${seed}" \
  --run-id "$run_id" \
  --run-dir "$run_dir"
