"""Reproduction: a contact created by an obstacle position update must be scored even
if the state it creates is resolved (physics push-out) or the episode exits right after.

The challenge loops checked gripper links only AFTER env._scene.step(), so the state
right after `obstacle.set_position(...)` (robot q_k, obstacle p_k) was checked for arm
links but not for gripper links. Fixed loops check both before and after the step.

Run: xvfb-run -a -s '-screen 0 1280x1024x24' python test_contact_after_obstacle_update.py
"""
import numpy as np
from pyrep.const import ObjectType, PrimitiveShape
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import ReachTarget

config = ObservationConfig()
config.set_all(False)
env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=config, headless=True)
env.launch()
task = env.get_task(ReachTarget)
task.reset()
grips = [s for s in task._robot.gripper.get_objects_in_tree(object_type=ObjectType.SHAPE) if s.is_collidable()]
finger = next(s for s in grips if 'finger' in s.get_name().lower())
obstacle = Shape.create(PrimitiveShape.CUBOID, [.03]*3, static=True, respondable=True, position=[0, 0, 3])
obstacle.set_collidable(True)
rows = []
for offset in np.linspace(0., .02, 5):
    # Evaluator actor update: obstacle placed so it overlaps the finger, then one step.
    obstacle.set_position(finger.get_position() + [0., 0., offset])
    grip_before = [g.get_name() for g in grips if g.check_collision(obstacle)]
    env._scene.step()
    grip_after = [g.get_name() for g in grips if g.check_collision(obstacle)]
    rows.append(dict(offset=float(offset), before=grip_before, after=grip_after))
    print(rows[-1], flush=True)
    obstacle.set_position([0, 0, 3])
    for _ in range(5):
        env._scene.step()
env.shutdown()
old_scored = [bool(r['after']) for r in rows]           # old loops: gripper only after step
new_scored = [bool(r['before'] or r['after']) for r in rows]
assert all(r['before'] for r in rows), 'setup: obstacle must overlap the finger at update time'
assert all(new_scored)
print('old loop scored', sum(old_scored), '/', len(rows), '; fixed loop scored', sum(new_scored), '/', len(rows))
