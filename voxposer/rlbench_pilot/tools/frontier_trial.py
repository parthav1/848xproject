"""Run the two RLBench baseline tasks on GPT-6.2 Sol using the shared $5 ledger."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from frontier_llm import BASE, LEDGER, MODEL, BUDGET, MAX_OUTPUT, connect


def costs() -> dict:
    """Report metered spend and outstanding maximum exposure separately."""
    with connect(LEDGER) as db:
        grouped = db.execute("SELECT state, COUNT(*), SUM(amount_nano) FROM calls GROUP BY state")
        groups = {state: {"calls": count, "usd": amount / 1e9} for state, count, amount in grouped}
    return {"ledger": str(LEDGER), "project_cap_usd": BUDGET / 1e9, "by_state": groups,
            "metered_usd": groups.get("metered", {}).get("usd", 0),
            "reserved_usd": groups.get("reserved", {}).get("usd", 0)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--costs", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--tasks", nargs="+", default=["PushButton", "TakeLidOffSaucepan"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episode-timeout", type=int, default=300)
    args = parser.parse_args()
    if args.costs:
        print(json.dumps(costs(), indent=2))
        return 0
    run = datetime.now(timezone.utc).strftime("frontier-%Y%m%dT%H%M%S%fZ")
    output = (args.output or ROOT / "runs" / run).resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, VOXPOSER_LLM_PROVIDER="openai", VOXPOSER_LLM_RUN=run)
    manifest = dict(model=MODEL, provider=BASE, reasoning_effort="low", tasks=args.tasks,
                    seeds=args.seeds, variation=0, run=run, episode_timeout=args.episode_timeout,
                    max_output_tokens=MAX_OUTPUT, costs_before=costs())
    manifest_path = output / "frontier_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    # Resolve the client interpreter from this checkout even when launched with system Python.
    code = subprocess.run([str(ROOT / ".venv-client/bin/python"), str(ROOT / "tools/run_rlbench_suite.py"),
                           "--output", str(output), "--episode-timeout", str(args.episode_timeout),
                           "--tasks", *args.tasks, "--seeds", *map(str, args.seeds)], env=env).returncode
    manifest["costs_after"] = costs()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["costs_after"], indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
