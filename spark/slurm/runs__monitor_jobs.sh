#!/bin/bash
# Emits one line when a project job (name r2-*|s1[4-9]-*) appears, changes state or disappears, and a heartbeat every 20 min.
prev=""; last=$(date +%s)
while true; do
  cur=$(squeue -u "$USER" -h -o "%i %j %T" | grep -E " (r[23]|s1[4-9])-" | sort)
  if [ "$cur" != "$prev" ]; then
    echo "JOBS CHANGED:"; diff <(echo "$prev") <(echo "$cur") | grep '^[<>]' ; [ -z "$cur" ] && echo "(no project jobs in queue)"
    prev="$cur"; last=$(date +%s)
  elif [ $(( $(date +%s) - last )) -ge 1200 ]; then
    echo "HEARTBEAT 20min: ${cur:-no project jobs}"; last=$(date +%s)
  fi
  sleep 20
done
