"""Oracle-based hidden-shift case construction, not a policy evaluation.

Prespecified grid: seeds3/5/11 x cube sizes6/10/15cm x Y shifts0/2/5cm.
Each seed keeps one native observation pose throughout its nine conditions.
"""
import itertools
import json
import sys
from pathlib import Path

import click
import numpy as np
from PIL import Image
from pyrep.const import ObjectType, PrimitiveShape
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import ReachTarget

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from path_adapter import install


@click.command()
@click.option('--output', required=True, type=click.Path(path_type=Path))
def main(output):
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        scope='Oracle-based camera visibility construction; no Qwen, recovery or policy success claim',
        protocol=dict(seeds=[3, 5, 11], cube_sizes_m=[.06, .10, .15],
                      target_y_shifts_m=[0., .02, .05], front_ray_fraction=.25,
                      image_size=[128, 128], observation_height_m=.3),
        notes=['All grid outcomes retained; no selection by task success.',
               'Box is placed relative to the original target, before target displacement.',
               'Contact checks cover the static observation pose versus the occluder, not the approach trajectory.',
               'Target masks are simulator truth; policy perception is not tested.'],
        seeds=[])
    install()
    for seed in report['protocol']['seeds']:
        np.random.seed(seed)
        config = ObservationConfig()
        config.set_all(False)
        for name in ['front', 'wrist']:
            camera = getattr(config, name+'_camera')
            camera.rgb = camera.mask = True
            camera.image_size = [128, 128]
        env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()),
                          obs_config=config, headless=True)
        env.launch()
        seed_result = dict(seed=seed, status='setup_started', trials=[])
        report['seeds'].append(seed_result)
        try:
            task = env.get_task(ReachTarget)
            task.sample_variation()
            task.reset()
            target = Shape('target')
            original_target = target.get_position().copy()
            arm = task._robot.arm
            path = arm.get_path(original_target+[0, 0, .3], quaternion=arm.get_tip().get_quaternion())
            for _ in range(300):
                done = path.step()
                env._scene.step()
                if done:
                    break
            if not done:
                raise RuntimeError('Native observation-pose approach did not finish')
            seed_result.update(observation_pose_joints=arm.get_joint_positions(),
                               observation_tip=arm.get_tip().get_position().tolist(),
                               original_target=original_target.tolist())
            front_position = env._scene._cam_front.get_position()
            box_position = original_target+.25*(front_position-original_target)
            robot_shapes = arm.get_objects_in_tree(object_type=ObjectType.SHAPE)
            robot_shapes += task._robot.gripper.get_objects_in_tree(object_type=ObjectType.SHAPE)
            target_ids = [target.get_handle()]+[obj.get_handle() for obj in target.get_objects_in_tree()]
            for size, shift in itertools.product([.06, .10, .15], [0., .02, .05]):
                target.set_position(original_target)
                box = Shape.create(PrimitiveShape.CUBOID, [size]*3, static=True,
                                   respondable=True, position=box_position, color=[.4]*3)
                box.set_collidable(True)
                target.set_position(original_target+[0, shift, 0])
                try:
                    obs = task.get_observation()
                    dest = output/f'seed{seed}'/f'size{size:.2f}_shift{shift:.2f}'
                    dest.mkdir(parents=True, exist_ok=True)
                    counts = {}
                    for name in ['front', 'wrist']:
                        mask = np.isin(getattr(obs, name+'_mask'), target_ids)
                        counts[name] = int(mask.sum())
                        Image.fromarray(getattr(obs, name+'_rgb')).save(dest/f'{name}.png')
                        Image.fromarray(mask.astype(np.uint8)*255).save(dest/f'{name}_target_mask.png')
                    contacts = [obj.get_name() for obj in robot_shapes
                                if obj.is_collidable() and obj.check_collision(box)]
                    row = dict(seed=seed, cube_size_m=size, target_y_shift_m=shift,
                               status='measured', target_pixels=counts,
                               observation_pose_joints=arm.get_joint_positions(),
                               target_position=target.get_position().tolist(),
                               occluder_position=box.get_position().tolist(),
                               setup_robot_occluder_contacts=contacts,
                               front_hidden=counts['front']==0,
                               wrist_visible=counts['wrist']>0,
                               wrist_pixels_over20=counts['wrist']>20,
                               valid_hidden_shift_case=counts['front']==0 and counts['wrist']>0 and not contacts)
                    seed_result['trials'].append(row)
                    (dest/'result.json').write_text(json.dumps(row, indent=2))
                    print(json.dumps(row), flush=True)
                finally:
                    box.remove()
            seed_result['status'] = 'completed'
        except Exception as error:
            seed_result.update(status='setup_or_measurement_error', error=repr(error))
        finally:
            env.shutdown()
            (output/'summary.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
