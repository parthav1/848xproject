"""RLBench smoke test: the README's reinforcement-learning example (ReachTarget, joint velocity + discrete gripper),
headless, a few random steps; saves the front camera RGB of the reset observation to check rendering.
Run: cd /fs/gamma-projects/FFD3D/Junhui && pixi run xvfb-run -a -s "-screen 0 1280x1024x24" python scripts/smoke_test.py
"""
import numpy as np
from PIL import Image
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.tasks import ReachTarget

action_mode = MoveArmThenGripper(arm_action_mode=JointVelocity(), gripper_action_mode=Discrete())
env = Environment(action_mode, headless=True)
env.launch()

task = env.get_task(ReachTarget)
descriptions, obs = task.reset()
print('descriptions:', descriptions)
print('front_rgb', obs.front_rgb.shape, obs.front_rgb.dtype, 'mean', obs.front_rgb.mean())
Image.fromarray(obs.front_rgb).save('scripts/smoke_test_front_rgb.png')
for i in range(5):
    obs, reward, terminate = task.step(np.random.normal(size=env.action_shape))
    print('step', i, 'reward', reward, 'terminate', terminate)

env.shutdown()
print('SMOKE TEST OK')
