"""Summarize the matched three-seed button approach panel including planner failures."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path


def summarize(root):
    rows, layouts = [], {}
    for seed, count, policy in product(range(3), (0,2,4), ("stock","standard","whole_arm")):
        folder = root/f"count-{count}"/policy/f"seed-{seed}"
        exitcode = int((folder/"runner-exit.txt").read_text().strip())
        source = folder/"result.json"
        data = json.loads(source.read_text()) if source.is_file() else {}
        clutter = data.get("clutter",{})
        layout = clutter.get("obstacles")
        if layout is not None:
            key = (seed,count)
            if key in layouts and layouts[key] != layout:
                raise ValueError(f"Unmatched obstacle geometry in {folder}")
            layouts[key] = layout
        rows.append(dict(seed=seed, count=count, policy=policy, returncode=exitcode,
                         result_recorded=bool(data), clutter_recorded=bool(clutter),
                         goal_reached=bool(data.get("success") and exitcode == 0),
                         contact_free_success=bool(data.get("contact_free_success") and exitcode == 0),
                         arm_contact=clutter.get("arm_contact"),
                         gripper_contact=clutter.get("gripper_contact"),
                         error=(data.get("error") or "").splitlines()[-1:] or None,
                         final_error_m=data.get("final_error_m")))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    rows = summarize(args.root)
    args.csv.parent.mkdir(parents=True,exist_ok=True)
    with args.csv.open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for count,policy in product((0,2,4), ("stock","standard","whole_arm")):
        group = [r for r in rows if r["count"]==count and r["policy"]==policy]
        print(count,policy, {k:sum(bool(r[k]) for r in group) for k in
                             ("contact_free_success","goal_reached","arm_contact","gripper_contact","error")})
