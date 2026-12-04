"""CPU lid visibility/acquisition audit after an authored RLBench grasp.

No language model or recovery policy. Attachment and object transforms are
evaluator-only; rendered mask IDs label image-derived lid points explicitly.
"""
import json
from pathlib import Path

import click
import numpy as np
from PIL import Image
from pyrep.const import ObjectType
from pyrep.objects.vision_sensor import VisionSensor
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import TakeLidOffSaucepan

from attachment_pilot import CHANNELS


@click.command()
@click.option('--output', required=True, type=click.Path(path_type=Path))
@click.option('--seed', multiple=True, type=int, default=[11, 23, 31])
def main(output, seed):
    output.mkdir(parents=True, exist_ok=True)
    config = ObservationConfig()
    config.set_all(False)
    for channel in CHANNELS:
        setattr(config, channel, True)
    # RLBench deletes sensors disabled at launch. Retain front/wrist sensors,
    # then suppress acquisition while executing the authored setup demo.
    for name in ['front', 'wrist']:
        camera = getattr(config, name+'_camera')
        camera.set_all(True)
        camera.image_size = [320, 240]
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()),
                      obs_config=config, headless=True)
    env.launch()
    original_handle = VisionSensor.handle_explicitly
    acquisitions = {}

    def counted_handle(sensor):
        name = sensor.get_name()
        acquisitions[name] = acquisitions.get(name, 0)+1
        return original_handle(sensor)

    VisionSensor.handle_explicitly = counted_handle
    config.set_all_high_dim(False)
    outcomes = []
    try:
        task = env.get_task(TakeLidOffSaucepan)
        for current_seed in seed:
            for case in ['maintained', 'forced_release']:
                dest = output/f'seed{current_seed}'/case
                dest.mkdir(parents=True, exist_ok=True)
                observations, evaluator, views = [], [], []
                result = dict(seed=current_seed, case=case, status='initializing',
                              scope='Visibility/acquisition feasibility; no recovery performance',
                              setup='Same authored live demonstration as attachment_pilot.py')
                try:
                    np.random.seed(current_seed)
                    task.set_variation(0)
                    demos = task.get_demos(1, live_demos=True, max_attempts=1)
                    lid = task._task.lid
                    gripper = task._robot.gripper
                    result['setup_demo_steps'] = len(demos[0])
                    if lid not in gripper.get_grasped_objects():
                        raise RuntimeError('Authored demo did not leave lid attached')
                    if task.get_observation().gripper_open != 0.0:
                        raise RuntimeError('Authored demo did not leave gripper closed')
                    shapes = lid.get_objects_in_tree(object_type=ObjectType.SHAPE,
                                                     exclude_base=False)
                    lid_ids = [shape.get_handle() for shape in shapes]
                    result['evaluator_lid_mask_shapes'] = [
                        dict(name=shape.get_name(), handle=shape.get_handle()) for shape in shapes]
                    result['pre_event_joints'] = task._robot.arm.get_joint_positions()

                    def acquire_views(step):
                        for camera in ['front', 'wrist']:
                            settings = getattr(config, camera+'_camera')
                            settings.set_all(True)
                            before = acquisitions.copy()
                            obs = task.get_observation()
                            settings.set_all(False)
                            other = 'wrist' if camera == 'front' else 'front'
                            if getattr(obs, other+'_rgb') is not None:
                                raise RuntimeError('Unrequested camera RGB was acquired')
                            mask = np.isin(getattr(obs, camera+'_mask'), lid_ids)
                            points = getattr(obs, camera+'_point_cloud')[mask]
                            Image.fromarray(getattr(obs, camera+'_rgb')).save(dest/f'step{step}_{camera}.png')
                            Image.fromarray(mask.astype(np.uint8)*255).save(dest/f'step{step}_{camera}_lidmask.png')
                            np.save(dest/f'step{step}_{camera}_lidpoints.npy', points)
                            calls = {name: count-before.get(name, 0) for name, count in acquisitions.items()
                                     if count-before.get(name, 0)}
                            expected = {f'cam_{camera}': 1, f'cam_{camera}_mask': 1}
                            if calls != expected:
                                raise RuntimeError(f'Unexpected sensor acquisition counts: {calls}')
                            views.append(dict(step=step, camera=camera, lid_pixels=int(mask.sum()),
                                              image_point_centroid_world_m=np.median(points, axis=0).tolist() if len(points) else None,
                                              actual_sensor_handle_calls=calls))

                    for step in range(80):
                        if step == 20 and case == 'forced_release':
                            gripper.release()
                        env._scene.step()
                        obs = task.get_observation()
                        observations.append(dict(step=step, **{
                            name: np.asarray(getattr(obs, name)).tolist() for name in CHANNELS}))
                        evaluator.append(dict(step=step, attached=lid in gripper.get_grasped_objects(),
                                              lid_world=lid.get_position().tolist(),
                                              lid_relative_tip=lid.get_position(relative_to=task._robot.arm.get_tip()).tolist(),
                                              native_task_success=bool(task._task.success()[0])))
                        if step in [19, 25, 40, 79]:
                            acquire_views(step)
                    origin = np.asarray(evaluator[19]['lid_world'])
                    displacement = max(float(np.linalg.norm(np.asarray(row['lid_world'])-origin))
                                       for row in evaluator[20:])
                    result.update(status='measured', evaluator_max_post_displacement_m=displacement,
                                  evaluator_physical_drop_over_2cm=displacement > .02,
                                  final_evaluator_attached=evaluator[-1]['attached'])
                except Exception as error:
                    result.update(status='setup_or_measurement_failed', error=repr(error))
                finally:
                    config.set_all_high_dim(False)
                    (dest/'observations.json').write_text(json.dumps(observations, indent=2))
                    (dest/'evaluator_only.json').write_text(json.dumps(evaluator, indent=2))
                    (dest/'views.json').write_text(json.dumps(views, indent=2))
                    (dest/'result.json').write_text(json.dumps(result, indent=2))
                outcomes.append(result)
                print(json.dumps(result), flush=True)
    finally:
        VisionSensor.handle_explicitly = original_handle
        env.shutdown()
        (output/'summary.json').write_text(json.dumps(dict(
            results=outcomes, actual_handle_calls_including_setup=acquisitions,
            limitations=['Ground-truth object masks, not image detector validation',
                         'Forced attachment release, not frictional slip',
                         'No automatic grasp-state classifier or recovery tested']), indent=2))
    if any(result['status'] != 'measured' for result in outcomes):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
