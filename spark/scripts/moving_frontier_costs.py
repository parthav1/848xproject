"""Export per-request provider usage and spending for the moving-destination experiment."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


def summarize(ledger: Path, output: Path) -> dict:
    """Snapshot the moving bucket, keeping unresolved reservations separate from charges."""
    output.mkdir(exist_ok=True, parents=True)
    prefix = "spark-moving-v1/"
    categories = ("metered", "upper_bound", "reserved")
    totals = Counter()
    by_model = defaultdict(Counter)
    states = Counter()
    columns = ["started_utc","run","episode","model","billing_status","input_tokens","cached_tokens",
               "cache_write_tokens","output_tokens","reasoning_tokens","amount_nanodollars","amount_usd",
               "response_id","ledger_id","request_sha256"]
    with sqlite3.connect(ledger.resolve().as_uri()+"?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM calls WHERE run LIKE ? ORDER BY started,id", (prefix+"%",)).fetchall()
    with (output/"frontier-receipts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            usage = json.loads(row["usage"] or "{}") or {}
            details = usage.get("input_tokens_details") or {}
            status = row["state"]
            amount = row["amount_nano"]
            states[status] += 1
            totals[status] += amount
            by_model[row["model"]][status] += amount
            writer.writerow(dict(
                started_utc=datetime.fromtimestamp(row["started"],timezone.utc).isoformat(),
                run=row["run"][len(prefix):], episode=row["episode"], model=row["model"], billing_status=status,
                input_tokens=usage.get("input_tokens"), cached_tokens=details.get("cached_tokens"),
                cache_write_tokens=details.get("cache_write_tokens"), output_tokens=usage.get("output_tokens"),
                reasoning_tokens=(usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
                amount_nanodollars=amount, amount_usd=f"{amount/1e9:.9f}", response_id=row["response_id"],
                ledger_id=row["id"], request_sha256=row["prompt_sha256"],
            ))
    report = dict(request_count=len(rows), billing_status_counts=dict(states),
                  **{key+"_usd":totals[key]/1e9 for key in categories},
                  by_model={model:{key+"_usd":costs[key]/1e9 for key in categories}
                            for model, costs in sorted(by_model.items())})
    (output/"frontier-costs.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    print(json.dumps(summarize(options.ledger, options.output), indent=2))
