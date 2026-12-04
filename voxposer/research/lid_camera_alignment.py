"""Audit native RGB/mask calibration and per-shape lid segmentation.

One maintained authored grasp, no camera/shape parameter fixes applied.
"""
import json
from pathlib import Path

import click
import numpy as np
from PIL import Image
from pyrep.const import ObjectType, RenderMode
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import TakeLidOffSaucepan

from attachment_pilot import CHANNELS


@click.command()
@click.option('--output', required=True, type=click.Path(path_type=Path))
@click.option('--seed', default=11, type=int)
@click.option('--compare-renderers', is_flag=True, help='Diagnostic RGB OPENGL3 versus OPENGL comparison, holding state fixed.')
@click.option('--compare-opacity', is_flag=True, help='Diagnostic: render visual lid opaque (set_transparency(1.0)), then restore native material.')
@click.option('--isolate-lid', is_flag=True, help='Diagnostic: render only the visual lid in RGB/mask sensors, then restore the scene selection.')
def main(output, seed, compare_renderers, compare_opacity, isolate_lid):
    output.mkdir(parents=True, exist_ok=True)
    config = ObservationConfig()
    config.set_all(False)
    for channel in CHANNELS:
        setattr(config, channel, True)
    for camera in ['front', 'wrist']:
        settings = getattr(config, camera+'_camera')
        settings.set_all(True)
        settings.image_size = [320, 240]
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()),
                      obs_config=config, headless=True)
    env.launch()
    config.set_all_high_dim(False)
    try:
        task = env.get_task(TakeLidOffSaucepan)
        np.random.seed(seed)
        task.set_variation(0)
        demos = task.get_demos(1, live_demos=True, max_attempts=1)
        lid = task._task.lid
        if lid not in task._robot.gripper.get_grasped_objects():
            raise RuntimeError('Native authored demonstration did not leave lid attached')
        for _ in range(20):
            env._scene.step()
        for camera in ['front', 'wrist']:
            getattr(config, camera+'_camera').set_all(True)
        obs = task.get_observation()
        shapes = lid.get_objects_in_tree(object_type=ObjectType.SHAPE, exclude_base=False)
        shape_rows = [dict(name=shape.get_name(), handle=shape.get_handle(),
                           transparency=shape.get_transparency(), renderable=shape.is_renderable(),
                           texture_id=shape.get_texture().get_texture_id(),
                           bounding_box_local_m=shape.get_bounding_box(),
                           matrix_world=shape.get_matrix().tolist()) for shape in shapes]
        cameras = []
        for camera in ['front', 'wrist']:
            rgb_sensor = getattr(env._scene, '_cam_'+camera)
            mask_sensor = getattr(env._scene, '_cam_'+camera+'_mask')
            sensor_rows = []
            for sensor in [rgb_sensor, mask_sensor]:
                sensor_rows.append(dict(name=sensor.get_name(), matrix_world=sensor.get_matrix().tolist(),
                                        resolution=sensor.get_resolution(),
                                        perspective_angle_degrees=sensor.get_perspective_angle(),
                                        perspective_mode=sensor.get_perspective_mode().name,
                                        orthographic_size_m=sensor.get_orthographic_size(),
                                        near_clip_m=sensor.get_near_clipping_plane(),
                                        far_clip_m=sensor.get_far_clipping_plane(),
                                        render_mode=sensor.get_render_mode().name))
                sensor_rows[-1]['entity_to_render'] = sensor.get_entity_to_render()
            raw_mask = getattr(obs, camera+'_mask')
            ids, counts = np.unique(raw_mask, return_counts=True)
            histogram = [dict(handle=int(identifier), pixels=int(count))
                         for identifier, count in zip(ids, counts)]
            np.save(output/f'{camera}_raw_mask.npy', raw_mask)
            np.save(output/f'{camera}_depth.npy', getattr(obs, camera+'_depth'))
            Image.fromarray(getattr(obs, camera+'_rgb')).save(output/f'{camera}_rgb.png')
            per_shape = []
            for shape in shapes:
                mask = raw_mask == shape.get_handle()
                Image.fromarray(mask.astype(np.uint8)*255).save(output/f'{camera}_id{shape.get_handle()}.png')
                per_shape.append(dict(name=shape.get_name(), handle=shape.get_handle(), pixels=int(mask.sum())))
            cameras.append(dict(camera=camera, sensors=sensor_rows,
                                max_rgb_mask_matrix_difference=float(np.abs(rgb_sensor.get_matrix()-mask_sensor.get_matrix()).max()),
                                per_shape_pixels=per_shape, raw_id_histogram=histogram))
        renderer_comparison = []
        if compare_renderers:
            for camera in ['front', 'wrist']:
                sensor = getattr(env._scene, '_cam_'+camera)
                original_mode = sensor.get_render_mode()
                try:
                    for mode in [RenderMode.OPENGL3, RenderMode.OPENGL]:
                        sensor.set_render_mode(mode)
                        compared = task.get_observation()
                        rgb = getattr(compared, camera+'_rgb')
                        depth = getattr(compared, camera+'_depth')
                        mask = np.isin(getattr(compared, camera+'_mask'),
                                       [shape.get_handle() for shape in shapes])
                        Image.fromarray(rgb).save(output/f'{camera}_{mode.name}_rgb.png')
                        np.save(output/f'{camera}_{mode.name}_depth.npy', depth)
                        renderer_comparison.append(dict(camera=camera, rgb_render_mode=mode.name,
                                                        mask_lid_pixels=int(mask.sum()),
                                                        masked_depth_quantiles=np.quantile(depth[mask], [.05, .5, .95]).tolist() if mask.any() else None))
                finally:
                    sensor.set_render_mode(original_mode)
        opacity_comparison = []
        if compare_opacity:
            visual = next(shape for shape in shapes if shape.get_name() == 'saucepan_lid_visual')
            original_transparency = visual.get_transparency()
            try:
                # PyRep set_transparency(v): v is OPACITY (CoppeliaSim transparency factor), 0.0 = fully transparent in RGB.
                visual.set_transparency(1.0)
                opaque = task.get_observation()
                for camera in ['front', 'wrist']:
                    rgb = getattr(opaque, camera+'_rgb')
                    depth = getattr(opaque, camera+'_depth')
                    mask = getattr(opaque, camera+'_mask')
                    Image.fromarray(rgb).save(output/f'{camera}_opaque_lid_rgb.png')
                    np.save(output/f'{camera}_opaque_lid_depth.npy', depth)
                    opacity_comparison.append(dict(camera=camera, native_transparency=original_transparency,
                                                   diagnostic_transparency=1.0,
                                                   raw_mask_unchanged=bool(np.array_equal(mask, getattr(obs, camera+'_mask'))),
                                                   mean_absolute_rgb_change=float(np.abs(rgb.astype(float)-getattr(obs, camera+'_rgb')).mean()),
                                                   max_depth_change=float(np.abs(depth-getattr(obs, camera+'_depth')).max())))
            finally:
                visual.set_transparency(original_transparency)
        isolated_comparison = []
        if isolate_lid:
            visual = next(shape for shape in shapes if shape.get_name() == 'saucepan_lid_visual')
            vertices, triangles, normals = visual.get_mesh_data()
            np.savez_compressed(output/'visual_lid_mesh.npz', vertices=vertices, triangles=triangles, normals=normals)
            for camera in ['front', 'wrist']:
                sensors = [getattr(env._scene, '_cam_'+camera),
                           getattr(env._scene, '_cam_'+camera+'_mask')]
                original_entities = [sensor.get_entity_to_render() for sensor in sensors]
                original_transparency = visual.get_transparency()
                try:
                    for sensor in sensors:
                        sensor.set_entity_to_render(visual.get_handle())
                    for label, transparency in [('native', original_transparency), ('opaque', 1.0)]:
                        visual.set_transparency(transparency)
                        isolated = task.get_observation()
                        rgb = getattr(isolated, camera+'_rgb')
                        mask = getattr(isolated, camera+'_mask') == visual.get_handle()
                        Image.fromarray(rgb).save(output/f'{camera}_isolated_{label}_rgb.png')
                        Image.fromarray(mask.astype(np.uint8)*255).save(output/f'{camera}_isolated_{label}_mask.png')
                        isolated_comparison.append(dict(camera=camera, material=label,
                                                        lid_pixels=int(mask.sum())))
                finally:
                    visual.set_transparency(original_transparency)
                    for sensor, entity in zip(sensors, original_entities):
                        sensor.set_entity_to_render(entity)
        report = dict(seed=seed, setup_demo_steps=len(demos[0]),
                      scope='Native RGB/mask alignment diagnostic; no calibration or shape changes',
                      pre_snapshot_joints=task._robot.arm.get_joint_positions(),
                      lid_shapes=shape_rows, cameras=cameras,
                      renderer_comparison=renderer_comparison,
                      opacity_comparison=opacity_comparison,
                      isolated_comparison=isolated_comparison)
        (output/'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        env.shutdown()


if __name__ == '__main__':
    main()
