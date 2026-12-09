"""Export matched outcomes and measured distractor motion for unmodified PutRubbishInBin."""

import argparse
import csv
import json
from pathlib import Path

from frontier_trial import costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    placements = {}
    for run in args.runs:
        records = json.loads((run / "episodes.json").read_text())
        if sorted((r["task"], r["seed"]) for r in records) != [("PutRubbishInBin", s) for s in (0, 1, 2)]:
            raise ValueError(f"Incomplete paired run: {run}")
        for r in records:
            motion = r.get("native_distractors", {})
            if "initial_m" in motion:
                start = [round(v, 4) for xyz in motion["initial_m"] for v in xyz]
                if placements.setdefault(r["seed"], start) != start:
                    raise ValueError("Different native tomato poses for paired trials")
            rows.append(dict(model=r.get("model"), run=run.name, seed=r["seed"], status=r["status"],
                             final_success=int(r["status"]=="completed" and bool(r.get("final_success"))),
                             reached=int(bool(r.get("success"))), actions=r["action_count"],
                             tomato1_max_m=motion.get("max_displacement_m", [None,None])[0],
                             tomato2_max_m=motion.get("max_displacement_m", [None,None])[1],
                             physics_ticks_recorded=motion.get("physics_ticks"), error=r.get("error","")))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "native-distractors.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ledger = costs()
    (args.output / "costs.json").write_text(json.dumps(ledger, indent=2)+"\n")


if __name__ == "__main__":
    main()
