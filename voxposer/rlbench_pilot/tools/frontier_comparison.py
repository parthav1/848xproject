"""Export the matched frontier/Qwen task outcomes and itemized frontier spend."""

import argparse
import csv
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from frontier_llm import LEDGER, connect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier", type=Path, required=True, help="Directory holding Slurm shard directories")
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    qwen = json.loads((args.qwen / "episodes.json").read_text())
    manifests = sorted(args.frontier.rglob("frontier_manifest.json"))
    if not manifests:
        parser.error("No frontier manifests found")
    actual = []
    run_ids = []
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text())
        run_ids.append(manifest["run"])
        actual.extend(json.loads((manifest_path.parent / "episodes.json").read_text()))
    pairs = {(r["task"], r["seed"]) for r in actual}
    reference = {(r["task"], r["seed"]): r for r in qwen}
    if len(actual) != len(pairs) or len(qwen) != len(reference) or pairs != set(reference):
        parser.error("Paired effect estimates require every baseline scene exactly once")
    counts = {}
    outcomes = []
    for model, group in (("Qwen2.5-Coder-14B-Instruct", qwen), ("GPT-6.2 Sol", actual)):
        for r in group:
            earlier = reference[(r["task"], r["seed"])]
            if earlier.get("instruction") != r.get("instruction") or earlier.get("variation") != r.get("variation"):
                parser.error("Cannot compare episodes with missing/different reset instructions or variations")
            done = r["status"] == "completed"
            hit, final = done and bool(r.get("success")), done and bool(r.get("final_success"))
            row = dict(model=model, task=r["task"], seed=r["seed"], status=r["status"],
                       reached_and_completed=hit, final_success=final, actions=r["action_count"],
                       error=r.get("error", "") if r["status"] == "error" else "")
            outcomes.append(row)
            for task in (r["task"], "all"):
                summary = counts.setdefault(model, {}).setdefault(task, dict(episodes=0, reached=0, final=0,
                                                                         errors=0, timeouts=0))
                summary["episodes"] += 1
                summary["reached"] += hit
                summary["final"] += final
                summary["errors"] += r["status"] == "error"
                summary["timeouts"] += r["status"] == "timeout"
    with (args.output / "paired_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(outcomes[0]))
        writer.writeheader()
        writer.writerows(sorted(outcomes, key=lambda r: (r["task"], r["seed"], r["model"])))
    with connect(LEDGER) as db:
        db.row_factory = sqlite3.Row
        paid = []
        for record in db.execute("SELECT * FROM calls ORDER BY started"):
            if record["run"] not in run_ids:
                continue
            row = dict(record)
            row["usage"] = json.loads(row["usage"]) if row["usage"] else None
            paid.append(row)
    (args.output / "api_calls.json").write_text(json.dumps(paid, indent=2) + "\n")
    paired = {(r["model"], r["task"], r["seed"]): r["final_success"] for r in outcomes}
    discordances = {"both_final": 0, "qwen_only": 0, "frontier_only": 0, "neither_final": 0}
    labels = {(True, True): "both_final", (True, False): "qwen_only",
              (False, True): "frontier_only", (False, False): "neither_final"}
    for t, s in pairs:
        discordances[labels[paired["Qwen2.5-Coder-14B-Instruct", t, s], paired["GPT-6.2 Sol", t, s]]] += 1
    summary = {"by_model": counts, "paired_final": discordances,
               "frontier_run": str(args.frontier), "qwen_run": str(args.qwen),
               "metered_usd": sum(r["amount_nano"] for r in paid if r["state"] == "metered") / 1e9,
               "unresolved_reservations_usd": sum(r["amount_nano"] for r in paid if r["state"] == "reserved") / 1e9}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
