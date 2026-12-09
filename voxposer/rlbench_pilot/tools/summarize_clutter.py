"""Aggregate the scheduled native PushButton clutter grid, including incomplete trials."""

import argparse
import csv
import json
from pathlib import Path


CELLS = [(0, "original"), (0, "off-the-shelf"), (2, "original"), (2, "off-the-shelf"),
         (4, "original"), (4, "off-the-shelf"), (4, "shift-resume"), (4, "shift-refresh")]


def summarize(run, output):
    rows, layouts = [], {}
    # Seed 3 failed the common pretrial feasibility screen. The Slurm array
    # includes the remaining five seeds across every cell, including controls.
    for index in (*range(24), *range(32, 48)):
        seed = index // len(CELLS)
        count, method = CELLS[index % len(CELLS)]
        trial = run / f"trial-{index}"
        path = trial / "episode.json"
        record = json.loads(path.read_text()) if path.is_file() else {}
        clutter = record.get("clutter", {})
        exit_path = trial / "runner-exit.txt"
        rc = int(exit_path.read_text()) if exit_path.exists() else None
        completed = rc == 0 and record.get("status") == "completed"
        if completed and (clutter["count"], clutter["seed"]) != (count, seed):
            raise ValueError(f"Metadata mismatch at {path}")
        geometry = clutter.get("obstacles", [])
        if geometry:
            positions = [(x["center_m"], x["radius_m"], x["height_m"]) for x in geometry]
            stored = layouts.setdefault((seed, count), positions)
            if stored != positions:
                raise ValueError(f"Different geometry for the same seed and condition at {trial}")
        arm, hand = clutter.get("arm_contact"), clutter.get("gripper_contact")
        # On timeout, contacts observed before the last snapshot remain true, absence is unknown.
        if not completed:
            arm, hand = (True if arm else None), (True if hand else None)
        successful = completed and bool(record.get("final_success"))
        rows.append(dict(trial=index, seed=seed, obstacles=count, method=method,
                         status="completed" if completed else "timeout" if rc in (124,137) else "incomplete",
                         exit_code=rc, final_success=int(successful),
                         collision_free_success=int(successful and arm is False and hand is False),
                         arm_contact=arm, gripper_contact=hand, links=" ".join(clutter.get("arm_shapes", [])),
                         clutter_volume_m3=clutter.get("occupied_volume_m3"),
                         spacing_m=clutter.get("minimum_spacing_m"),
                         arm_action_errors=len(record.get("arm_action_errors", [])),
                         error=record.get("error",""), physics_ticks=clutter.get("physics_ticks"),
                         map_replans=sum(r["replan"] for r in record.get("resume_events", []))))
    for seed in range(6):
        if (seed, 2) in layouts and (seed, 4) in layouts:
            if layouts[(seed, 2)] != layouts[(seed, 4)][:2]:
                raise ValueError(f"Clutter levels use different background obstacles for seed {seed}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "clutter-trials.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for count, method in CELLS:
        cell = [r for r in rows if (r["obstacles"], r["method"]) == (count, method)]
        summary.append(dict(count=count, method=method, attempted=len(cell),
                            completed=sum(r["status"] == "completed" for r in cell),
                            final_success=sum(r["final_success"] for r in cell),
                            collision_free_success=sum(r["collision_free_success"] for r in cell),
                            arm_contact=sum(r["arm_contact"] is True for r in cell),
                            gripper_contact=sum(r["gripper_contact"] is True for r in cell),
                            unknown_arm_contact=sum(r["arm_contact"] is None for r in cell)))
    (output / "clutter-summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for row in summarize(args.run, args.output):
        print(row)
