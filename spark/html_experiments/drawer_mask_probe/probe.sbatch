#!/usr/bin/env bash
#SBATCH --job-name=ov-grounding
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/project_overview/v2/media_grounding/raw/probe-%j.log
set -eo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
export HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
source scripts/env.sh
export SPARK_NO_ORACLE=1 SPARK_PHRASES_V2=1 SPARK_PICK_REGROUND_GATE_M=0.05 SPARK_MOTION_FIX=1
nvidia-smi --query-gpu=name --format=csv
python /fs/gamma-projects/FFD3D/Junhui/project_overview/v2/media_grounding/tools/probe_dedupe.py \
  /fs/gamma-projects/FFD3D/Junhui/project_overview/v2/media_grounding/raw 33 0 45 49
