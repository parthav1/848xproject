#!/usr/bin/env bash
#SBATCH --job-name=rs-smoke
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/robostream_research/runs/slurm/smoke-%j.log
set -euo pipefail
export PATH=/fs/gamma-projects/FFD3D/Junhui/miniconda3/bin:$PATH
export COPPELIASIM_ROOT=/fs/gamma-projects/FFD3D/Junhui/CoppeliaSim
export LD_LIBRARY_PATH=$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
cd /fs/gamma-projects/FFD3D/Junhui/robostream_research
xvfb-run -a -s '-screen 0 1280x1024x24' ./run_rlbench_generic.sh \
  --mode control_record \
  --conda-env robostream \
  --config configs/rlbench/long_horizon/stack_three_colors.json \
  --vlm-backend qwen \
  --vlm-model Qwen/Qwen3-VL-8B-Instruct \
  --run-id smoke_stack_s1 \
  --run-dir /fs/gamma-projects/FFD3D/Junhui/robostream_research/runs/smoke_stack_s1
