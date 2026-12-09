"""Audit the six paired seeds per model and export one row per scheduled trial."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read_panel(run: Path) -> list:
    rows = []
    for index in range(24):
        seed = index // 4
        condition = ("pause", "pause", "shift", "shift")[index % 4]
        policy = ("resume", "refresh")[index % 2]
        path = run / f"trial-{index}" / "episode.json"
        result = json.loads(path.read_text()) if path.is_file() else {}
        event = result.get("interruption", {})
        checks = result.get("resume_events", [])
        status = result.get("status", "missing")
        if status == "completed":
            if (result["seed"], result["condition"], result["policy"]) != (seed, condition, policy):
                raise ValueError(f"Wrong trial assignment at {path}")
            if len(checks) != 1 or event.get("after_action") != 4:
                raise ValueError(f"Missing expected interruption at {path}")
            if event["success_before"] or event["success_after"]:
                raise ValueError(f"Task already satisfied at disturbance at {path}")
        rows.append(dict(run=run.name, trial=index, seed=seed, condition=condition, policy=policy,
                         model=result.get("model"), status=status,
                         final_success=int(status == "completed" and bool(result.get("final_success"))),
                         observed_shift_m=checks[0]["map_shift_m"] if checks else None,
                         replans=sum(c["replan"] for c in checks),
                         actions=result.get("action_count"),
                         frozen_trace_sha256=result.get("frozen_trace_sha256"),
                         before=event.get("target_before_m"), after=event.get("target_after_m")))
    for i in range(0, len(rows), 2):
        a, b = rows[i:i + 2]
        if a["status"] == b["status"] == "completed":
            if a["frozen_trace_sha256"] != b["frozen_trace_sha256"] or any(
                max(abs(x-y) for x, y in zip(a[k], b[k])) > 0.001 for k in ("before", "after")
            ):
                raise ValueError(f"Unmatched program or button placement on seed {a['seed']}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [r for run in args.runs for r in read_panel(run)]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "button-trials.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    for run in args.runs:
        for condition in ("pause", "shift"):
            for policy in ("resume", "refresh"):
                group = [r for r in rows if (r["run"], r["condition"], r["policy"]) ==
                         (run.name, condition, policy)]
                shifts = [r["observed_shift_m"] for r in group if r["observed_shift_m"] is not None]
                summaries.append(dict(run=run.name, model=next((r["model"] for r in group if r["model"]), None),
                                      condition=condition, policy=policy, attempted=len(group),
                                      completed=sum(r["status"] == "completed" for r in group),
                                      final_success=sum(r["final_success"] for r in group),
                                      replans=sum(r["replans"] for r in group),
                                      median_shift_m=median(shifts) if shifts else None))
    (args.output / "button-summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
