"""Run isolated RLBench episodes, preserving failures in the evaluation denominator."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def summarize(episodes: list) -> dict:
    """Include timeouts and errors rather than reporting success on completed runs only."""
    successes = sum(row.get("status") == "completed" and bool(row.get("success")) for row in episodes)
    final_successes = sum(row.get("status") == "completed" and bool(row.get("final_success")) for row in episodes)
    return {"episodes": len(episodes), "successes": successes,
            "final_successes": final_successes,
            "final_success_rate": final_successes / len(episodes) if episodes else None,
            "observed_successes": sum(bool(row.get("success")) for row in episodes),
            "success_rate": successes / len(episodes) if episodes else None,
            "completed": sum(row.get("status") == "completed" for row in episodes),
            "errors": sum(row.get("status") == "error" for row in episodes),
            "timeouts": sum(row.get("status") == "timeout" for row in episodes),
            "arm_action_errors": sum(len(row.get("arm_action_errors", [])) for row in episodes)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["PushButton", "TakeLidOffSaucepan"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--episode-timeout", type=int, default=600)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    episodes = []

    def terminate(signum, frame):
        raise KeyboardInterrupt("Suite terminated")

    signal.signal(signal.SIGTERM, terminate)
    for task in args.tasks:
        if not task.isidentifier():
            parser.error("Task names must be RLBench Python class names")
        for seed in args.seeds:
            episode_dir = output / f"{task}-seed{seed}"
            episode_dir.mkdir(exist_ok=False)
            command = ["bash", str(ROOT / "tools/run_simulator.sh"), sys.executable,
                       str(ROOT / "tools/rlbench_episode.py"), "--task", task,
                       "--seed", str(seed), "--variation", "0", "--output", str(episode_dir)]
            timed_out = False
            with (episode_dir / "episode.log").open("w") as stream:
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    process.wait(timeout=args.episode_timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    # Also clean up Xvfb if its wrapper exits before its child.
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            path = episode_dir / "episode.json"
            row = json.loads(path.read_text()) if path.exists() else {
                "task": task, "seed": seed, "success": False, "status": "error",
                "error": "No result produced; see episode.log",
            }
            row["exit_code"] = process.returncode
            if timed_out:
                row["status"] = "timeout"
            elif process.returncode != 0 or row.get("status") == "running":
                row["status"] = "error"
            episodes.append(row)
            (output / "episodes.json").write_text(json.dumps(episodes, indent=2) + "\n")
            (output / "rlbench_summary.json").write_text(json.dumps(summarize(episodes), indent=2) + "\n")
            print(f"{task} seed={seed}: {row['status']}, reached_success={row.get('success')}, "
                  f"final_success={row.get('final_success')}", flush=True)
    print(json.dumps(summarize(episodes), indent=2), flush=True)
    # A completed but unsuccessful task is an experimental outcome, not a crash.
    return int(any(row["status"] != "completed" for row in episodes))


if __name__ == "__main__":
    raise SystemExit(main())
