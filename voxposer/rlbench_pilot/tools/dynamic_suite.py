"""Run a matched panel of dynamic reach trials in isolated CoppeliaSim processes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("uninterrupted", "pause", "obstacle")
METHODS = ("resume", "standard", "replan")


def run_trial(item, args):
    condition, method, seed = item
    out = args.output / condition / method / f"seed-{seed}"
    log = args.output / "logs" / f"{condition}-{method}-{seed}.txt"
    cmd = ["bash", str(ROOT/"tools/run_simulator.sh"), str(ROOT/".venv-client/bin/python"),
           str(ROOT/"tools/dynamic_episode.py"), "--condition", condition,
           "--method", method, "--seed", str(seed), "--output", str(args.output),
           "--scene-attempts", str(args.scene_attempts)]
    if seed in args.frame_seeds:
        cmd.append("--frames")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", LP_NUM_THREADS="1")
    with log.open("w") as stream:
        process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                   cwd=ROOT, start_new_session=True)
        try:
            rc = process.wait(timeout=args.timeout)
            status = "error" if rc else "completed"
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            status = "timeout"
    result_file = out/"episode.json"
    if not result_file.exists():
        out.mkdir(parents=True, exist_ok=True)
        result_file.write_text(json.dumps(dict(condition=condition, method=method, seed=seed,
                status=status if status != "completed" else "error", success=False,
                arm_collision=None, frames=[], step_count=None, replan_seconds=None), indent=2)+"\n")
    row = json.loads(result_file.read_text())
    row["runner_status"] = status
    row["returncode"] = process.returncode
    if status != "completed":
        row["simulator_status"] = row["status"]
        row["simulator_success"] = row["success"]
        row.update(status=status, success=False)
    result_file.write_text(json.dumps(row, indent=2)+"\n")
    print(f"{condition} {method} seed {seed}: {row['status']}, success={row['success']}",flush=True)
    return row["status"] == "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1,7)))
    parser.add_argument("--frame-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--scene-attempts", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"logs").mkdir()
    manifest = dict(seeds=args.seeds, frame_seeds=args.frame_seeds, methods=args.methods,
                    conditions=args.conditions, timeout_s=args.timeout, workers=args.workers, scene_attempts=args.scene_attempts)
    (args.output/"protocol.json").write_text(json.dumps(manifest,indent=2)+"\n")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda item: run_trial(item,args),
                                product(args.conditions,args.methods,args.seeds)))
    return int(not all(results))


if __name__ == "__main__":
    sys.exit(main())
