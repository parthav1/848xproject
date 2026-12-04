"""Measure front/wrist visibility in real RLBench rendering; no policy claim."""
import itertools
import json
import sys
from pathlib import Path

import click
import numpy as np
from PIL import Image
from pyrep.const import ObjectType, PrimitiveShape
from pyrep.objects.shape import Shape
from pyrep.objects.vision_sensor import VisionSensor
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
@click.option('--approach', is_flag=True, help='Move arm to30cm above target through native planning before measurement.')
@click.option('--selective', is_flag=True, help='Acquire wrist only after front has zero target pixels; retain physical sensors.')
def main(output, approach, selective):
    output.mkdir(parents=True, exist_ok=True)
    config = ObservationConfig()
    config.set_all(False)
    for name in ['front', 'wrist']:
        camera = getattr(config, name+'_camera')
        camera.rgb, camera.mask = True, True
        camera.image_size = [320, 240]
    install()
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()), obs_config=config, headless=True)
    env.launch()
    original_handle = VisionSensor.handle_explicitly
    acquisitions = {}
    def counted_handle(sensor):
        name = sensor.get_name()
        acquisitions[name] = acquisitions.get(name, 0)+1
        return original_handle(sensor)
    VisionSensor.handle_explicitly = counted_handle
    if selective:
        config.wrist_camera.rgb = config.wrist_camera.mask = False
    rows = []
    try:
        task = env.get_task(ReachTarget)
        np.random.seed(0)
        task.sample_variation()
        task.reset()
        target = Shape('target')
        center = target.get_position()
        if approach:
            arm = task._robot.arm
            path = arm.get_path(center+[0, 0, .3], quaternion=arm.get_tip().get_quaternion())
            for _ in range(300):
                done = path.step()
                env._scene.step()
                if done:
                    break
            if not done:
                raise RuntimeError('Observation-pose approach did not finish')
        camera_position = env._scene._cam_front.get_position()
        robot_shapes = task._robot.arm.get_objects_in_tree(object_type=ObjectType.SHAPE)
        robot_shapes += task._robot.gripper.get_objects_in_tree(object_type=ObjectType.SHAPE)

        def measure(label):
            before = acquisitions.copy()
            obs = task.get_observation()
            counts = {}
            if selective:
                assert obs.wrist_rgb is None and obs.wrist_mask is None
                counts['front'] = int(np.count_nonzero(obs.front_mask == target.get_handle()))
                counts['wrist'] = None
                Image.fromarray(obs.front_rgb).save(output/f'{label}_front.png')
                if counts['front'] == 0:
                    config.front_camera.rgb = config.front_camera.mask = False
                    config.wrist_camera.rgb = config.wrist_camera.mask = True
                    wrist = task.get_observation()
                    assert wrist.front_rgb is None and wrist.front_mask is None
                    counts['wrist'] = int(np.count_nonzero(wrist.wrist_mask == target.get_handle()))
                    Image.fromarray(wrist.wrist_rgb).save(output/f'{label}_wrist.png')
                    config.front_camera.rgb = config.front_camera.mask = True
                    config.wrist_camera.rgb = config.wrist_camera.mask = False
                (output/f'{label}_acquisitions.json').write_text(json.dumps({name: count-before.get(name,0) for name,count in acquisitions.items() if count-before.get(name,0)}, indent=2))
                return counts
            for name in ['front', 'wrist']:
                counts[name] = int(np.count_nonzero(getattr(obs, name+'_mask') == target.get_handle()))
                Image.fromarray(getattr(obs, name+'_rgb')).save(output/f'{label}_{name}.png')
            return counts

        baseline = measure('baseline')
        for fraction, size in itertools.product([.25, .5, .75], [.06, .10, .15]):
            position = center+fraction*(camera_position-center)
            box = Shape.create(PrimitiveShape.CUBOID, [size]*3, static=True,
                               respondable=True, position=position, color=[.4, .4, .4])
            box.set_collidable(True)
            label = f'f{fraction}_s{size}'
            counts = measure(label)
            contacts = [obj.get_name() for obj in robot_shapes if obj.is_collidable() and obj.check_collision(box)]
            rows.append(dict(fraction=fraction, size_m=size, position=position.tolist(),
                             target_pixels=counts, robot_contacts=contacts,
                             front_hidden_wrist_visible=counts['front']==0 and counts['wrist']>20,
                             sensor_switch_candidate=counts['front']==0 and counts['wrist']>20 and not contacts))
            box.remove()
        report = dict(scope='Visibility/initial-contact feasibility; optional native observation-pose approach, no recovery validation',
                      approach_used=approach, observation_pose_joints=task._robot.arm.get_joint_positions(),
                      selective_acquisition=selective,
                      acquisition_calls_including_setup=acquisitions,
                      perception='simulator object-mask visibility, not an image detector',
                      target=center.tolist(), front_camera=camera_position.tolist(), baseline_pixels=baseline, trials=rows)
        (output/'summary.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        VisionSensor.handle_explicitly = original_handle
        env.shutdown()


if __name__ == '__main__':
    main()
