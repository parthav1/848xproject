"""Image test: a shape added at run time must appear in RGB, depth and mask.

Root cause of the "new object in depth/mask but not RGB" bug: PyRep's
Shape.set_transparency(v) sets CoppeliaSim's transparency factor, which is the
OPACITY (1.0 = opaque, 0.0 = invisible) and also switches the shape to translucent
rendering. The diagnostics called set_transparency(0.0) meaning "opaque", which made
the marker invisible in the RGB pass while depth and the color-coded mask pass still
drew it. Rendering and buffer handling are fine.

Run (needs the sim, ~1 min):
  xvfb-run -a -s '-screen 0 1280x1024x24' python test_rgb_new_object.py <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pyrep.const import PrimitiveShape
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import ReachTarget

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
config = ObservationConfig()
config.set_all(False)
config.front_camera.set_all(True)
env = Environment(MoveArmThenGripper(JointVelocity(), Discrete()), obs_config=config, headless=True)
env.launch()
task = env.get_task(ReachTarget)
task.reset()
camera = env._scene._cam_front.get_matrix()


def observe():
    obs = task.get_observation()
    return obs.front_rgb, obs.front_depth, obs.front_mask


base_rgb, base_depth, _ = observe()
Image.fromarray(base_rgb).save(out/'baseline_rgb.png')
measured = {}
for label, opacity in [('default', None), ('opacity1', 1.0), ('opacity0', 0.0)]:
    marker = Shape.create(PrimitiveShape.SPHERE, [.1]*3, static=True, respondable=False,
                          position=camera[:3, 3] + .6*camera[:3, 2], color=[1., 0., 1.])
    if opacity is not None:
        marker.set_transparency(opacity)
    rgb, depth, mask = observe()
    marker.remove()
    inside = mask == marker.get_handle()
    rgb_changed = np.abs(rgb.astype(int) - base_rgb.astype(int)).max(-1) > 5
    magenta = (rgb[..., 0].astype(int) - rgb[..., 1] > 30) & (rgb[..., 2].astype(int) - rgb[..., 1] > 30)
    measured[label] = dict(mask_px=int(inside.sum()),
                           depth_changed_px=int((np.abs(depth - base_depth) > 1e-4)[inside].sum()),
                           rgb_changed_px=int(rgb_changed[inside].sum()),
                           rgb_magenta_px=int(magenta[inside].sum()))
    Image.fromarray(rgb).save(out/f'{label}_rgb.png')
    Image.fromarray(inside.astype(np.uint8)*255).save(out/f'{label}_mask.png')
    print(label, measured[label], flush=True)
env.shutdown()

for label in ['default', 'opacity1']:
    row = measured[label]
    assert row['mask_px'] > 100 and row['depth_changed_px'] > .9*row['mask_px'], row
    assert row['rgb_magenta_px'] > .9*row['mask_px'], f'{label}: opaque marker missing from RGB: {row}'
row = measured['opacity0']
assert row['mask_px'] > 100 and row['depth_changed_px'] > .9*row['mask_px'], row
assert row['rgb_magenta_px'] < .1*row['mask_px'], f'opacity 0 should be invisible in RGB: {row}'
print('PASS: new opaque shape visible in RGB/depth/mask; set_transparency(0.0) hides it from RGB only')
