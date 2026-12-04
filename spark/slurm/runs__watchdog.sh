#!/usr/bin/env bash
# Liveness watchdog: prints STALL lines (and a status line every 15 min). Run under Monitor.
T=/tmp/claude-19192/-fs-gamma-projects-FFD3D-Junhui-spark-research/b5defd56-c55e-4673-baf9-cf68c14762de/tasks
MAIN=$HOME/.claude/projects/-fs-gamma-projects-FFD3D-Junhui-spark-research/b5defd56-c55e-4673-baf9-cf68c14762de.jsonl
R=/fs/gamma-projects/FFD3D/Junhui/spark_research
AGENTS="${WATCH_AGENTS:-}"   # space-separated agent task ids still expected to run
age() { echo $(( ( $(date +%s) - $(stat -L -c %Y "$1" 2>/dev/null || echo 0) ) / 60 )); }
n=0
while true; do
  out=""
  a=$(age "$MAIN"); [ "$a" -ge 25 ] && out+="STALL main-session transcript idle ${a} min; "
  for ag in $AGENTS; do
    f=$T/$ag.output; [ -e "$f" ] || continue
    a=$(age "$f"); [ "$a" -ge 10 ] && out+="STALL subagent $ag idle ${a} min; "
  done
  while read -r id name st pend; do
    case "$st" in
      RUNNING) lf=$(ls -t $R/runs/slurm/*${id%%_*}*.log 2>/dev/null | head -1); [ -n "$lf" ] && a=$(age "$lf") && [ "$a" -ge 20 ] && out+="STALL job $id $name log idle ${a} min; " ;;
      PENDING) [ $((n % 15)) -eq 0 ] && [ "${pend:-0}" -ge 45 ] && out+="WAIT job $id $name pending ${pend} min -> do not wait, work offline/resubmit; " ;;
    esac
  done < <(squeue -u "$USER" -h -o "%i %j %T %V" | grep -E " r[23]-" | awk '{cmd="date +%s -d "$4; cmd | getline t; close(cmd); now=systime(); printf "%s %s %s %d\n",$1,$2,$3,(now-t)/60}')
  [ -n "$out" ] && echo "$out"
  n=$((n+1)); [ $((n % 15)) -eq 0 ] && echo "status $(date +%H:%M): main idle $(age $MAIN) min; r3 jobs: $(squeue -u $USER -h -o '%j %T' | grep -E '^r[23]-' | sort | uniq -c | tr '\n' ';')"
  sleep 60
done
