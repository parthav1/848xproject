"""Sim test (decisions.md 21): with CORRECTED_OBJECT_NAMES, MeatOffGrill exposes chicken and steak as separate,
visible objects in both variations. Run like the other sim tests (xvfb-run + CoppeliaSim env, see README)."""
import os
import sys

import numpy as np
from run_voxposer import CORRECTED_OBJECT_NAMES, SOURCE

os.chdir(SOURCE)
sys.path.insert(0, str(SOURCE))
from envs.rlbench_env import VoxPoserRLBench
from rlbench import tasks

env = VoxPoserRLBench()
env.task_object_names.update(CORRECTED_OBJECT_NAMES)
env.load_task(tasks.MeatOffGrill)
assert env.get_object_names() == ['grill', 'chicken', 'steak'], env.get_object_names()
for variation in (0, 1):
    env.task.set_variation(variation)   # env.reset() would sample a variation
    descriptions, obs = env.task.reset()
    env.latest_obs = env._process_obs(obs)
    chicken, steak = env.name2ids['chicken'], env.name2ids['steak']
    assert chicken and steak and not set(chicken) & set(steak)
    for name in ('chicken', 'steak'):
        points, _ = env.get_3d_obs_by_name(name)
        print(variation, descriptions[0], name, len(points), np.round(points.mean(0), 3))
        assert len(points) > 0
env.rlbench_env.shutdown()
print('PASS')
