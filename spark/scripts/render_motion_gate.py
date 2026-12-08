"""Render the preregistered first state for all four object pairs in the motion-gate follow-up."""
import argparse
import json
from pathlib import Path

from render_moving_destination import render


LABELS = {"stale":"Resume frozen path", "native":"Always monitor", "gated":"Motion-gated monitor"}


def render_examples(root: Path, manifest: Path, output: Path) -> None:
    """Retain all four assigned state-30 shift demonstrations independent of outcome."""
    lines = ["# First-state motion-gate recordings","","Each video shows the shift condition on the first scheduled state for one object pair. The three panels use the same simulator control-step clock. Each stops at its scored terminal frame.","","| Task | Interruption reached | Frozen path | Always monitor | Gated monitor | Recording |","|---|---|---|---|---|---|"]
    for case in json.loads(manifest.read_text())["cases"]:
        pair = f"{case['data_suite']}-t{case['task_id']}"
        state = case["evaluation_states"][0]
        if state != 30:
            raise ValueError("Expected new state block to begin at 30")
        name = f"{pair}-s{state}"
        dest = output/name
        render(root/"confirm"/pair/f"s{state}", "shift", list(LABELS), dest, "comparison", LABELS)
        result = json.loads((dest/"comparison.json").read_text())
        reached = {entry["interrupted"] for entry in result["arms"]}
        if len(reached) != 1:
            raise ValueError(f"Inconsistent interruption stage in {pair}")
        statuses = ["Pass" if entry["success"] else "Fail" for entry in result["arms"]]
        links = f"[Video]({name}/comparison.mp4) · [Final frames]({name}/comparison-terminal.png)"
        line = (result["instruction"], "Yes" if reached.pop() else "No", *statuses, links)
        lines.append("| " + " | ".join(line) + " |")
    (output/"README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results/moving-destination/motion-gate"))
    parser.add_argument("--manifest",type=Path,default=Path("spark/configs/moving_gate_tasks.json"))
    args = parser.parse_args()
    render_examples(args.root,args.manifest,args.root/"media")
