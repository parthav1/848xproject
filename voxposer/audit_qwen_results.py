"""Audit this pilot's raw evidence without changing its original results.

The explicit semantic review below is a human-readable pilot annotation, not
an automatic language-model correctness classifier. Numerical corruption and
process teardown are recorded separately from the task's observed outcome.
"""

import json
import math
from pathlib import Path

import click

MODEL_REVISION = "aedcc2d42b622764e023cf882b6652e646b95671"
TASKS = ["TakeLidOffSaucepan", "SlideBlockToTarget", "PutRubbishInBin"]


@click.command()
@click.option("--run", type=click.Path(path_type=Path, exists=True), required=True)
def main(run):
    run = run.resolve()
    rows, reruns = [], []
    source_manifest = run / "source_manifest.json"
    trial_ids = (
        [(item["task"], item["seed"]) for item in json.loads(source_manifest.read_text())["trials"]]
        if source_manifest.exists()
        else [(task, seed) for task in TASKS for seed in (0, 1)]
    )
    for task, seed in trial_ids:
            trial = run / f"{task}_{seed}"
            log_path = trial / "program.log"
            log = log_path.read_text() if log_path.exists() else ""
            result_path = trial / "result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else None
            code_path = trial / "exit_code.txt"
            exit_code = int(code_path.read_text()) if code_path.exists() else None
            trajectory_path = trial / "trajectory.json"
            trajectory = json.loads(trajectory_path.read_text()) if trajectory_path.exists() else []
            invalid_steps = [
                index for index, state in enumerate(trajectory)
                if not all(math.isfinite(v) for v in state["tip"] + state["joints"])
            ]
            numerical_warning = (
                "arm_configuration_path.py" in log
                and "divide by zero" in log
            )
            teardown_error = "'VoxPoserRLBench' object has no attribute 'shutdown'" in log
            evidence = {
                "raw_result": str(result_path) if result else None,
                "program_log": str(log_path),
                "trajectory": str(trajectory_path) if trajectory else None,
                "nonfinite_state_indices": invalid_steps,
                "pyrep_zero_length_path_warning": numerical_warning,
                "teardown_api_error": teardown_error,
                "nonfinite_guard_triggered": bool(result and result.get('error') == "RuntimeError('Simulator produced non-finite robot state')"),
            }
            retry = False
            if invalid_steps or evidence['nonfinite_guard_triggered']:
                category = "numerically_invalid_execution"
                retry = True
            elif exit_code == 124 and numerical_warning:
                category = "numerical_timeout"
                retry = True
            elif result and result["final_success"]:
                category = "observed_task_success"
            elif result and task == "TakeLidOffSaucepan" and seed == 1 and run.name == "8574633":
                category = "specification_failure"
                evidence["semantic_review"] = (
                    "language_calls.json call 0 instructs grasp the saucepan for leave the pan open; "
                    "the lid should be removed. No successful trajectory state."
                )
            elif result:
                category = "task_failure_unclassified"
                evidence["recorded_error"] = result.get("error")
            elif exit_code is None:
                category = "pending_or_running"
            else:
                category = "process_failure_unclassified"
            # Retry only established numerical failures after the trial process exits.
            retry = retry and exit_code is not None
            rows.append({
                "task": task, "seed": seed, "category": category,
                "process_exit_code": exit_code,
                "recorded_final_success": result["final_success"] if result else None,
                "evidence": evidence, "rerun_for_numerical_repair": retry,
            })
            if retry:
                reruns.append({"task": task, "seed": seed, "reason": category,
                               "source_trial": str(trial)})
    report = {
        "source_run": str(run), "model_revision": MODEL_REVISION,
        "interpretation": "Pilot outcomes; do not count numerical failures as model failures.",
        "trials": rows,
    }
    manifest = {
        "source_run": str(run), "model": "Qwen/Qwen2.5-Coder-14B-Instruct",
        "revision": MODEL_REVISION, "dtype": "bfloat16", "trials": reruns,
    }
    (run / "failure_taxonomy.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (run / "numerical_reruns.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(json.dumps({"classified_trials": len(rows), "numerical_reruns": len(reruns)}))


if __name__ == "__main__":
    main()
