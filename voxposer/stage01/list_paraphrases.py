"""RLBench descriptions (paraphrases) of the variation that run_voxposer.py samples for one task and seed.

Same order of calls as run_voxposer.py (seed, launch, load_task, reset), one simulator launch per call.
run_voxposer.py records `descriptions` in result.json, so the list is re-checked on every episode.
"""
import json
import os
import sys
from pathlib import Path

import click
import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'voxposer_src'
sys.path.insert(0, str(SOURCE))


@click.command()
@click.option('--task', required=True)
@click.option('--seed', required=True, type=int)
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(task, seed, out):
    from envs.rlbench_env import VoxPoserRLBench
    from rlbench import tasks
    os.chdir(SOURCE)
    np.random.seed(seed)
    env = VoxPoserRLBench()
    try:
        env.load_task(getattr(tasks, task))
        descriptions, _ = env.reset()
        out.write_text(json.dumps(dict(task=task, seed=seed, variation=env.task._variation_number,
                                       variation_count=env.task.variation_count(),
                                       descriptions=list(descriptions)), indent=2))
    finally:
        env.rlbench_env.shutdown()


if __name__ == '__main__':
    main()
