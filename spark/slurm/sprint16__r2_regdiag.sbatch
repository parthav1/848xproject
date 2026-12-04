#!/usr/bin/env bash
#SBATCH --job-name=r2-regdiag
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-regdiag-%j.log
# Offline VLM predicate variants on saved frames (needs results/round2/pred_diag2/b0/goal.json from job 8710311).
set -euo pipefail
export UV_CACHE_DIR=/fs/gamma-projects/FFD3D/Junhui/.cache/uv
export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export PORT=8890 OPENAI_BASE_URL=http://127.0.0.1:8890/v1 OPENAI_API_KEY=EMPTY
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
source scripts/env.sh
python runs/sprint16/region_diag.py > results/round2/region_diag.txt 2>&1
