"""Verify every matched scene, runner exit, and completion metric for a dynamic suite."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path


def verify(root):
    protocol = json.loads((root / "protocol.json").read_text())
    matched = {}
    summary = {}
    eligibility = Counter()
    poses = ("goal", "start", "q_start", "obstacle_final", "nominal_tip_clearance_m",
             "obstacle_radius_m", "goal_tolerance_m", "pause_waypoint", "accepted_draw",
             "rejected_draws", "timestep_s")
    for condition, method, seed in product(protocol["conditions"], protocol["methods"], protocol["seeds"]):
        path = root / condition / method / f"seed-{seed}" / "episode.json"
        row = json.loads(path.read_text())
        if (row["condition"], row["method"], row["seed"]) != (condition, method, seed):
            raise ValueError(f"Episode identity mismatch at {path}")
        scene = [row.get(k) for k in poses]
        if seed not in matched:
            matched[seed] = scene
            eligibility.update(r["reason"] for r in row.get("rejected_draws", []))
        elif matched[seed] != scene:
            raise ValueError(f"Scene manifest differs between matched cells at {path}")
        if row["status"] == "completed":
            expected = (not row["arm_collision"] and not row.get("planning_failure")
                        and row["final_distance_m"] <= row["goal_tolerance_m"])
            if row["success"] != expected or row["returncode"] != 0:
                raise ValueError(f"Inconsistent success accounting at {path}")
        cell = summary.setdefault(condition,{}).setdefault(method,Counter())
        cell["attempts"] += 1
        cell["completed"] += int(row["status"] == "completed")
        cell["contact"] += int(bool(row["arm_collision"]))
        cell["success"] += int(row["success"])
    return dict(conditions=summary, accepted_draws_one_based={seed: scene[8]+1 for seed,scene in matched.items()},
                pretrial_rejections=eligibility, geometry_identical_across_cells=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("suite", type=Path)
    root = args.parse_args().suite
    checked = verify(root)
    (root/"verified.json").write_text(json.dumps(checked, indent=2)+"\n")
    print(json.dumps(checked,indent=2))
