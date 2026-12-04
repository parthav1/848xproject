"""Expose return-to-origin interventions that can hide between observations."""
import json
from pathlib import Path

import click
import numpy as np


@click.command()
@click.argument("run", type=click.Path(exists=True, path_type=Path))
def main(run):
    rows = []
    for path in sorted(run.glob("*/interventions.json")):
        events = json.loads(path.read_text())
        result = json.loads((path.parent / "result.json").read_text())
        net = float(np.linalg.norm(np.array(events[-1]["after"]) - events[0]["before"]))
        rows.append(dict(trial=path.parent.name, events=len(events),
                         net_displacement_m=net, returned_to_initial=net < 1e-5,
                         event_steps=[event["step"] for event in events],
                         final_success=result["final_success"]))
    report = dict(trials=rows, limitation="A return between observation boundaries can leave a cached map unchanged. Final task success does not establish detection of each transient displacement.",
                  next_comparison="Keep this return condition; add a separately labeled persistent displacement condition and log observation times. Do not retune the 2 cm threshold on these outcomes.")
    (run / "returning_target_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
