#!/usr/bin/env bash
#SBATCH --job-name=r2-offvlm
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --exclude=gammagpu[00-09,22]
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/fs/gamma-projects/FFD3D/Junhui/spark_research/runs/slurm/r2-offvlm-%j.log
# Offline VLM predicate variants on saved frames (needs results/round2/pred_diag2/b0/goal.json from job 8710311).
set -euo pipefail
export PATH=/fs/gamma-projects/FFD3D/Junhui/.local/bin:$PATH HF_HOME=/fs/gamma-projects/FFD3D/Junhui/.cache/huggingface
export PORT=8890 OPENAI_BASE_URL=http://127.0.0.1:8890/v1 OPENAI_API_KEY=EMPTY
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
source scripts/env.sh
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEM=0.62 MAX_SEQS=4 bash scripts/serve_planner.sh > results/round2/offline_vllm.log 2>&1 &
V=$!; trap 'kill $V 2>/dev/null || true' EXIT
for _ in $(seq 80); do curl -sf --max-time 5 http://127.0.0.1:8890/v1/models | grep -qF Qwen && break; sleep 5; done
python runs/sprint16/offline_vlm.py results/round2/pred_diag2/b0/goal.json results/round2/offline_vlm.json
