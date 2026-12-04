"""Scene facts for the E2 family design (no policy): object poses/bboxes, parents, flags, waypoint dummies,
visible mask pixels per camera at the initial state, VoxPoser workspace bounds. PutRubbishInBin and LampOff, seeds 0, 1."""
import os
import sys
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'voxposer_src'
os.chdir(SOURCE)
sys.path.insert(0, str(SOURCE))
from envs.rlbench_env import VoxPoserRLBench
from pyrep.const import ObjectType
from pyrep.objects.object import Object
from rlbench import tasks

env = VoxPoserRLBench()
TASKS = sys.argv[1:] or ['PutRubbishInBin', 'LampOff']
print('workspace', env.workspace_bounds_min, env.workspace_bounds_max)
for task in TASKS:
    env.load_task(getattr(tasks, task))
    for seed in (0, 1):
        np.random.seed(seed)
        env.reset()
        base = env.task._task.get_base()
        print('==', task, seed, 'base', base.get_name(), np.round(base.get_position(), 3))
        for obj in base.get_objects_in_tree(exclude_base=False):
            parent = obj.get_parent()
            line = f'  {obj.get_name():28s} type={obj.get_type().name:16s} parent={str(parent.get_name() if parent else None):20s} pos={np.round(obj.get_position(), 3)}'
            if obj.get_type() == ObjectType.SHAPE:
                s = env.rlbench_env._pyrep.get_objects_in_tree(object_type=ObjectType.SHAPE)
                from pyrep.objects.shape import Shape
                sh = Shape(obj.get_handle())
                bb = sh.get_bounding_box()
                line += f' bbox={np.round(bb, 3)} coll={sh.is_collidable()} resp={sh.is_respondable()} dyn={sh.is_dynamic()} rend={sh.is_renderable()}'
            print(line)
        obs = env.latest_obs
        for name, ids in env.name2ids.items():
            px = {cam: int(np.isin(getattr(obs, f'{cam}_mask'), ids).sum()) for cam in env.camera_names}
            print('  visible', name, px)
        print('  tip', np.round(env.task._robot.arm.get_tip().get_position(), 3), 'joints', np.round(env.task._robot.arm.get_joint_positions(), 3))

# waypoint extension strings (oracle design)
for task in TASKS:
    env.load_task(getattr(tasks, task))
    np.random.seed(0)
    env.reset()
    print(task, [(w._waypoint.get_name(), w.get_ext()) for w in env.task._task.get_waypoints()])
env.rlbench_env.shutdown()
