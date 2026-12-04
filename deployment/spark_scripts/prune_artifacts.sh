#!/usr/bin/env bash
# Free space from bulky files of NEW experiments (sprint 13 and later). Dry run unless --apply is given.
# Removes only: trace frame images (trace/**/*.jpg), vllm.log, *.partial.json, core.* files.
# Keeps always: goal.json, run.log, resolved_config.json, *.npz traces, videos, *.md, code.
# A directory that contains a file named KEEP is skipped (put one where representative frames are needed for the report).
# Refuses anything under Sprint 9-12 results, and anything outside results/ and runs/ of sprint 13+.
set -uo pipefail
cd /fs/gamma-projects/FFD3D/Junhui/spark_research
APPLY=0; [ "${1:-}" = "--apply" ] && APPLY=1
total=0; n=0
MANIFEST=runs/prune_manifest.tsv
[ -e "$MANIFEST" ] || printf 'time\tbytes\tpath\n' > "$MANIFEST"
while IFS= read -r -d '' f; do
  case "$f" in
    results/sprint9*|results/sprint10*|results/sprint11*|results/sprint12*|runs/sprint9*|runs/sprint10*|runs/sprint11*|runs/sprint12*) continue;;
  esac
  d=$f
  keep=0
  while [ "$d" != "." ] && [ "$d" != "/" ]; do d=$(dirname "$d"); [ -e "$d/KEEP" ] && { keep=1; break; }; done
  [ "$keep" = 1 ] && continue
  sz=$(stat -c %s "$f"); total=$((total+sz)); n=$((n+1))
  if [ "$APPLY" = 1 ]; then
    printf '%s\t%s\t%s\n' "$(date -Is)" "$sz" "$f" >> "$MANIFEST"
    rm -f -- "$f"
  fi
done < <(find results/sprint1[3-9]* results/sprint[2-9][0-9]* runs/sprint1[3-9]* runs/sprint[2-9][0-9]* -type f \
  \( -path '*/trace/*.jpg' -o -name 'vllm.log' -o -name '*.partial.json' -o -name 'core.*' \) -print0 2>/dev/null)
mode=DRY-RUN; [ "$APPLY" = 1 ] && mode=DELETED
echo "$mode files=$n bytes=$total"
