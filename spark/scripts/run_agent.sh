#!/usr/bin/env bash
# Unattended research driver. Start inside tmux:
#   tmux new -d -s spark_agent "bash scripts/run_agent.sh"
# Each iteration resumes the same Kiro conversation headlessly, lets it work one turn, then sleeps.
# Stop by creating ./STOP in the repo root, or by killing the tmux session.
# Needs a prior login (kiro-cli login --use-device-flow) or KIRO_API_KEY in the environment.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
MAX_ITERS=${MAX_ITERS:-40}
SLEEP_S=${SLEEP_S:-1200}
mkdir -p runs/agent_logs
PROMPT="Continue the SPARK research project. Follow .kiro/steering/spark-research.md. Read RESEARCH_LOG.md (NEXT STEPS) and the state of this project's SLURM jobs, then do the next step of the working loop."
for i in $(seq 1 "$MAX_ITERS"); do
  if [ -e STOP ]; then echo "STOP file found, exiting"; break; fi
  LOG="runs/agent_logs/iter_$(date +%Y%m%d_%H%M%S)_${i}.log"
  echo "[$(date -Is)] iteration $i -> $LOG"
  RES=()
  if [ "$i" -gt 1 ] || [ -n "${RESUME_FIRST:-}" ]; then RES=(--resume); fi
  timeout 6h kiro-cli chat --no-interactive --trust-workspace --trust-all-tools "${RES[@]}" "$PROMPT" > "$LOG" 2>&1
  echo "[$(date -Is)] iteration $i exit=$?"
  sleep "$SLEEP_S"
done
