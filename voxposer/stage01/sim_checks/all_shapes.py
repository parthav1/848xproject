"""collidable / respondable / dynamic flags of every shape in the 9 VoxPoser task scenes (seed 0)."""
import json
import numpy as np
from pyrep.const import ObjectType
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench import tasks

config = ObservationConfig(); config.set_all(False)
env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=config, headless=True)
env.launch()
out = {}
for name in ['PutRubbishInBin', 'LampOff', 'OpenWineBottle', 'PushButton', 'TakeOffWeighingScales', 'MeatOffGrill',
             'SlideBlockToTarget', 'TakeLidOffSaucepan', 'TakeUmbrellaOutOfUmbrellaStand']:
    t = env.get_task(getattr(tasks, name)); np.random.seed(0); t.reset()
    shapes = env._pyrep.get_objects_in_tree(object_type=ObjectType.SHAPE)
    out[name] = {s.get_name(): dict(collidable=bool(s.is_collidable()), respondable=bool(s.is_respondable()),
                                    dynamic=bool(s.is_dynamic())) for s in shapes}
open('all_shapes.json', 'w').write(json.dumps(out, indent=1))
env.shutdown()
