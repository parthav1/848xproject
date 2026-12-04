"""TakeOffWeighingScales: success_detector pose/size relative to the scales tray (scene layout check)."""
import numpy as np
from pyrep.objects.proximity_sensor import ProximitySensor
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench import tasks
config = ObservationConfig(); config.set_all(False)
env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=config, headless=True)
env.launch()
t = env.get_task(tasks.TakeOffWeighingScales)
for seed in [0, 1]:
    np.random.seed(seed); t.reset()
    d = ProximitySensor('success_detector'); tray = Shape('scales_tray_physical')
    print('seed', seed, 'detector pos', np.round(d.get_position(), 3), 'relative to tray', np.round(d.get_position(relative_to=tray), 3),
          'tray pos', np.round(tray.get_position(), 3), 'tray orient', np.round(tray.get_orientation(), 3), flush=True)
    print('detector bbox', np.round(d.get_bounding_box(), 3), 'children', [c.get_name() for c in d.get_objects_in_tree()], flush=True)
    for c in d.get_objects_in_tree():
        try:
            print('  child', c.get_name(), np.round(c.get_position(), 3), np.round(Shape(c.get_handle()).get_bounding_box(), 3))
        except Exception as e:
            print('  child', c.get_name(), repr(e))
env.shutdown()
