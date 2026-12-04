"""The Panda hand ('Panda_gripper') must be classified as gripper, not as an arm link.

PyRep's get_objects_in_tree() excludes the base object by default, and 'Panda_gripper' is the
gripper's base object (a collidable shape). With the default, a hand contact lands in
arm_link_contacts and counts as a collision in run_voxposer.py.

Run: xvfb-run -a -s '-screen 0 1280x1024x24' python test_gripper_hand_classification.py
"""
from pathlib import Path

import numpy as np
from pyrep.const import ObjectType, PrimitiveShape
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import ReachTarget

source = (Path(__file__).parent/'run_voxposer.py').read_text()
assert 'gripper.get_objects_in_tree(object_type=ObjectType.SHAPE, exclude_base=False)' in source

config = ObservationConfig()
config.set_all(False)
env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=config, headless=True)
env.launch()
task = env.get_task(ReachTarget)
task.reset()
gripper = task._robot.gripper
default = {s.get_name() for s in gripper.get_objects_in_tree(object_type=ObjectType.SHAPE) if s.is_collidable()}
fixed = {s.get_name() for s in gripper.get_objects_in_tree(object_type=ObjectType.SHAPE, exclude_base=False) if s.is_collidable()}
print('default:', sorted(default), 'fixed:', sorted(fixed))
assert 'Panda_gripper' not in default and 'Panda_gripper' in fixed
# A small cube straddling the +x face of the hand's bounding box touches the hand (mesh collision is
# surface-based, so a cube inside the hand would not), and the fixed set scores it as gripper.
hand = Shape('Panda_gripper')
box = hand.get_bounding_box()
face = hand.get_matrix() @ np.array([box[1], (box[2]+box[3])/2, (box[4]+box[5])/2, 1.])
cube = Shape.create(PrimitiveShape.CUBOID, [.02]*3, static=True, respondable=False, position=face[:3].tolist())
cube.set_collidable(True)
arm_shapes = [s for s in task._robot.arm.get_objects_in_tree(object_type=ObjectType.SHAPE) if s.is_collidable()]
hits = {s.get_name() for s in arm_shapes if s.check_collision(cube)}
print('hits:', sorted(hits))
assert 'Panda_gripper' in hits and not (hits - fixed), hits
env.shutdown()
print('ok')
