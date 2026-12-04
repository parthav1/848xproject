"""Why does arm.get_path to 12 cm above the rubbish with the initial tip orientation fail? (oracle debugging)"""
import os
import sys
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'voxposer_src'
os.chdir(SOURCE)
sys.path.insert(0, str(SOURCE))
from envs.rlbench_env import VoxPoserRLBench
from pyrep.objects.shape import Shape
from rlbench import tasks
from transforms3d.quaternions import axangle2quat, qmult

env = VoxPoserRLBench()
env.load_task(tasks.PutRubbishInBin)
np.random.seed(0)
env.reset()
arm = env.task._robot.arm
tip = arm.get_tip()
q = tip.get_quaternion()
print('tip', tip.get_position(), 'quat xyzw', q, 'euler', tip.get_orientation())
c = Shape('rubbish').get_position()
for name, kwargs in [('quaternion', dict(quaternion=q)), ('euler', dict(euler=tip.get_orientation())),
                     ('quaternion list', dict(quaternion=list(q)))]:
    for target in [c + [0, 0, 0.12], c + [0, 0, 0.3], tip.get_position() + [0, 0, -0.1]]:
        try:
            arm.get_path(target, **kwargs)
            print(name, np.round(target, 3), 'OK')
        except Exception as e:
            print(name, np.round(target, 3), 'FAIL', repr(e))
        try:
            cfg = arm.solve_ik_via_jacobian(target, **kwargs)
            print('   jacobian ik OK')
        except Exception as e:
            print('   jacobian ik FAIL', repr(e))
        try:
            cfgs = arm.get_configs_for_tip_pose(target, **kwargs)
            print('   sampling ik', len(cfgs))
        except Exception as e:
            print('   sampling ik FAIL', repr(e))
env.rlbench_env.shutdown()
