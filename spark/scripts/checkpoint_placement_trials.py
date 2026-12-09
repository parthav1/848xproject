"""Run the native evaluator with an atomic, resumable record for each episode."""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

from spark_bench import run_libero_pro as native


def main() -> None:
    evaluate = native.run_trial
    model = os.environ["SPARK_LLM_MODEL"]
    url = os.environ["OPENAI_BASE_URL"] + "/models"

    def check_server() -> None:
        with urlopen(url, timeout=10) as response:
            if model not in [item["id"] for item in json.load(response)["data"]]:
                raise RuntimeError("The allocated planner is unavailable")

    def checkpoint(env, init_states, trial, task_info, cfg):
        state = cfg.trial_offset + trial
        directory = Path(cfg.output_dir, "episodes")
        directory.mkdir(exist_ok=True)
        target = directory / f"state{state:02d}.json"
        identity = {"model": model, "revision": os.environ["QWEN_REVISION"],
                    "source": os.environ["SPARK_PLACEMENT_FINGERPRINT"],
                    "sam3": os.environ["SAM3_CKPT_REVISION"], "config": dataclasses.asdict(cfg),
                    "instruction": task_info["instruction"], "state": state}
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if target.exists():
            record = json.loads(target.read_text())
            if record["fingerprint"] != fingerprint or record["trial_meta"]["trial"] != trial:
                raise ValueError(f"Checkpoint differs from requested protocol: {target}")
            return record["trial_meta"]
        check_server()
        meta = evaluate(env, init_states, trial, task_info, cfg)
        check_server()
        record = {"fingerprint": fingerprint, "state": state, "trial_meta": meta,
                  "slurm_job": os.environ["SLURM_JOB_ID"]}
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(target)
        return meta

    native.run_trial = checkpoint
    native.main()


if __name__ == "__main__":
    main()
