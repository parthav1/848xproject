"""Properties of shapes involved in E1 collisions/undo (evaluator questions only; no policy)."""
import numpy as np
from pyrep.const import ObjectType
from pyrep.objects.shape import Shape
from pyrep.objects.proximity_sensor import ProximitySensor
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench import tasks

config = ObservationConfig(); config.set_all(False)
env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=config, headless=True)
env.launch()
for task, names in [(tasks.TakeOffWeighingScales, ['peppers_boundary', 'scales_body']),
                    (tasks.LampOff, ['lampshade']), (tasks.MeatOffGrill, ['grill']),
                    (tasks.SlideBlockToTarget, ['block', 'target'])]:
    t = env.get_task(task); np.random.seed(0); t.reset()
    for n in names:
        s = Shape(n)
        bb = s.get_bounding_box()
        print(task.__name__, n, 'collidable', s.is_collidable(), 'respondable', s.is_respondable(), 'dynamic', s.is_dynamic(),
              'renderable', s.is_renderable(), 'transparency', s.get_transparency(), 'pos', np.round(s.get_position(), 3),
              'bbox', np.round(bb, 3), flush=True)
    if task is tasks.SlideBlockToTarget:
        sensor = ProximitySensor('success')
        print('slide success sensor pos', np.round(sensor.get_position(), 4), 'block detected now', sensor.is_detected(Shape('block')))
env.shutdown()
