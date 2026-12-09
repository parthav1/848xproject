#!/usr/bin/env bash
# Export the source and inputs of a scored run into an empty directory.
set -euo pipefail

usage() {
    echo "Usage: bash spark/scripts/prepare_replay.sh {placement|moving|motion-gate|moving-qwen|visual-skills} NEW_DIRECTORY" >&2
    exit 2
}
[[ $# == 2 ]] || usage
experiment=$1
dest=$2
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
moving=results/moving-destination
files=(spark/src spark/scripts spark/slurm spark/analysis)
manifests=()

case "$experiment" in
    placement)
        rev=2bdc683cd1d8a8ef7b2164fbbfc42102534c0c6e
        files+=(PLACEMENT_EVAL.md results/placement_eval/official-resets.json)
        manifests+=(results/placement_eval/source.sha256)
        logs=runs/placement
        ;;
    moving|motion-gate|moving-qwen)
        rev=62c6761af8eb69cbcf766f4d6fcfa29d53ac8159
        files+=(spark/configs "$moving/protocol.md")
        manifests+=("$moving/frozen-source.sha256")
        logs=runs/moving-destination
        if [[ $experiment == motion-gate ]]; then
            files+=("$moving/motion-gate/protocol.md")
            manifests+=("$moving/motion-gate/frozen-source.sha256")
        elif [[ $experiment == moving-qwen ]]; then
            files+=("$moving/qwen-full/protocol.md" ":(glob)$moving/confirm/*/s*/initial-plan.json")
            manifests+=("$moving/qwen-full/frozen-source.sha256")
        fi
        ;;
    visual-skills)
        rev=d62bfe44c43b0941f6850d8e9805009b7791e681
        files+=(results/score-improvement/README.md results/score-improvement/provenance/final-skills.tsv results/heldout_per_task.csv)
        logs=runs/visual-skill-logs
        ;;
    *) usage ;;
esac

git -C "$repo" cat-file -e "$rev^{commit}" || { echo 'A full clone of this repository is required.' >&2; exit 1; }
mkdir -- "$dest"
git -C "$repo" archive "$rev" -- "${files[@]}" "${manifests[@]}" | tar -x -C "$dest"
(
    cd "$dest"
    mkdir -p "$logs"
    for manifest in "${manifests[@]}"; do
        sha256sum --quiet -c "$manifest"
    done
)
printf 'Prepared %s at %s (source %s)\n' "$experiment" "$dest" "$rev"
