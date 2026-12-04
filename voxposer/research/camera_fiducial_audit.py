"""Fixed-state native RGB/mask alignment audit with an opaque colored sphere.

No calibration changes or manipulation policy; all new geometry is diagnostic.
"""
import hashlib
import json
from pathlib import Path

import click
import numpy as np
from PIL import Image
from pyrep.backend import sim
from pyrep.const import PrimitiveShape, RenderMode
from pyrep.objects.shape import Shape
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import TakeLidOffSaucepan

from attachment_pilot import CHANNELS


def summarize(mask):
    y, x = np.nonzero(mask)
    return dict(pixels=int(mask.sum()), centroid_xy=[float(x.mean()), float(y.mean())] if len(x) else None,
                bounding_box_xyxy=[int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(x) else None)


def sensor_parameters(sensor):
    return dict(name=sensor.get_name(), matrix=sensor.get_matrix().tolist(),
                entity_to_render=sensor.get_entity_to_render(),
                rendering_attributes=sim.simGetObjectInt32Parameter(
                    sensor.get_handle(), sim.sim_visionintparam_rendering_attributes),
                explicit_handling=sensor.get_explicit_handling(),
                render_mode=sensor.get_render_mode().name)


@click.command()
@click.option('--output', required=True, type=click.Path(path_type=Path))
@click.option('--seed', default=11, type=int)
@click.option('--refresh', type=click.Choice(['none', 'ui', 'physics']), default='none',
              help='Separate rendering lifecycle diagnostic; physics advances one explicitly recorded step.')
@click.option('--rgb-render-mode', type=click.Choice(['native', 'OPENGL']), default='native',
              help='Separate RGB renderer diagnostic; native preserves OPENGL3.')
def main(output, seed, refresh, rgb_render_mode):
    output.mkdir(parents=True, exist_ok=True)
    config = ObservationConfig()
    config.set_all(False)
    for channel in CHANNELS:
        setattr(config, channel, True)
    for camera in ['front', 'wrist']:
        settings = getattr(config, camera+'_camera')
        settings.set_all(True)
        settings.image_size = [320, 240]
        if rgb_render_mode == 'OPENGL':
            settings.render_mode = RenderMode.OPENGL
    env = Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(), Discrete()),
                      obs_config=config, headless=True)
    env.launch()
    config.set_all_high_dim(False)
    try:
        task = env.get_task(TakeLidOffSaucepan)
        np.random.seed(seed)
        task.set_variation(0)
        demos = task.get_demos(1, live_demos=True, max_attempts=1)
        if task._task.lid not in task._robot.gripper.get_grasped_objects():
            raise RuntimeError('Native authored demonstration did not leave lid attached')
        for _ in range(20):
            env._scene.step()
        for camera in ['front', 'wrist']:
            getattr(config, camera+'_camera').set_all(True)
        rows, refresh_records = [], []

        def refresh_scene(label):
            before_time = sim.simGetSimulationTime()
            before_joints = np.asarray(task._robot.arm.get_joint_positions())
            if refresh == 'ui':
                env._pyrep.step_ui()
            elif refresh == 'physics':
                env._scene.step()
            after_time = sim.simGetSimulationTime()
            joint_delta = float(np.abs(np.asarray(task._robot.arm.get_joint_positions())-before_joints).max())
            refresh_records.append(dict(label=label, method=refresh,
                                        simulator_time_before_s=before_time,
                                        simulator_time_after_s=after_time,
                                        max_joint_change_rad=joint_delta))
            if refresh == 'ui' and (before_time != after_time or joint_delta != 0.):
                raise RuntimeError('UI refresh advanced simulation or changed arm joints')
        # At 5cm depth the marker precedes the measured 7.85–10.71cm lid depth.
        placements = [[0., 0., .05], [.012, .008, .05], [-.012, -.008, .05]]
        for index, local in enumerate(placements):
            refresh_scene(f'placement{index}_baseline')
            baseline = task.get_observation()
            for camera in ['front', 'wrist']:
                Image.fromarray(getattr(baseline, camera+'_rgb')).save(output/f'placement{index}_{camera}_baseline.png')
            wrist_matrix = env._scene._cam_wrist.get_matrix()
            world = (wrist_matrix @ np.array(local+[1.]))[:3]
            marker = Shape.create(PrimitiveShape.SPHERE, [.008]*3, static=True,
                                  respondable=False, position=world, color=[1., 0., 1.])
            marker.set_collidable(False)
            marker.set_renderable(True)
            # PyRep set_transparency(v): v is OPACITY (CoppeliaSim transparency factor), 0.0 = fully transparent in RGB.
            marker.set_transparency(1.0)
            try:
                refresh_scene(f'placement{index}_marker')
                parameters_before = {camera+suffix: sensor_parameters(getattr(env._scene, '_cam_'+camera+suffix))
                                     for camera in ['front', 'wrist'] for suffix in ['', '_mask']}
                observed = task.get_observation()
                parameters_after = {camera+suffix: sensor_parameters(getattr(env._scene, '_cam_'+camera+suffix))
                                    for camera in ['front', 'wrist'] for suffix in ['', '_mask']}
                for camera in ['front', 'wrist']:
                    rgb = getattr(observed, camera+'_rgb')
                    before = getattr(baseline, camera+'_rgb').astype(float)
                    depth_before = getattr(baseline, camera+'_depth')
                    depth_after = getattr(observed, camera+'_depth')
                    delta = np.abs(rgb.astype(float)-before).max(axis=2)
                    changed = delta > 5.
                    colors = rgb.astype(float)
                    magenta = changed & (colors[:, :, 0]-colors[:, :, 1] > 30.) & (colors[:, :, 2]-colors[:, :, 1] > 30.)
                    mask = getattr(observed, camera+'_mask') == marker.get_handle()
                    name = f'placement{index}_{camera}'
                    Image.fromarray(rgb).save(output/f'{name}_rgb.png')
                    np.save(output/f'{name}_baseline_depth.npy', depth_before)
                    np.save(output/f'{name}_marker_depth.npy', depth_after)
                    for label, support in [('change', changed), ('magenta', magenta), ('mask', mask)]:
                        Image.fromarray(support.astype(np.uint8)*255).save(output/f'{name}_{label}.png')
                    mask_summary = summarize(mask)
                    magenta_summary = summarize(magenta)
                    union = np.logical_or(magenta, mask).sum()
                    sensor = getattr(env._scene, '_cam_'+camera)
                    near, far = sensor.get_near_clipping_plane(), sensor.get_far_clipping_plane()
                    rows.append(dict(placement=index, marker_local_wrist_m=local,
                                     marker_world_m=world.tolist(), camera=camera,
                                     marker_color=marker.get_color(),
                                     marker_transparency=marker.get_transparency(),
                                     marker_renderable=bool(marker.is_renderable()),
                                     marker_id_mask=mask_summary, rgb_change=summarize(changed),
                                     rgb_magenta=magenta_summary,
                                     rgb_baseline_sha256=hashlib.sha256(getattr(baseline, camera+'_rgb').tobytes()).hexdigest(),
                                     rgb_marker_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                                     depth_baseline_sha256=hashlib.sha256(depth_before.tobytes()).hexdigest(),
                                     depth_marker_sha256=hashlib.sha256(depth_after.tobytes()).hexdigest(),
                                     masked_depth_before_median_m=float(near+np.median(depth_before[mask])*(far-near)) if mask.any() else None,
                                     masked_depth_after_median_m=float(near+np.median(depth_after[mask])*(far-near)) if mask.any() else None,
                                     masked_max_depth_change_m=float(np.abs(depth_after[mask]-depth_before[mask]).max()*(far-near)) if mask.any() else None,
                                     rgb_sensor_before_acquisition=parameters_before[camera],
                                     rgb_sensor_after_acquisition=parameters_after[camera],
                                     mask_sensor_before_acquisition=parameters_before[camera+'_mask'],
                                     mask_sensor_after_acquisition=parameters_after[camera+'_mask'],
                                     magenta_mask_iou=float(np.logical_and(magenta, mask).sum()/union) if union else None,
                                     magenta_mask_centroid_distance_px=float(np.linalg.norm(np.array(magenta_summary['centroid_xy'])-mask_summary['centroid_xy'])) if magenta.any() and mask.any() else None))
            finally:
                marker.remove()
        cameras = []
        for camera in ['front', 'wrist']:
            for suffix in ['', '_mask']:
                sensor = getattr(env._scene, '_cam_'+camera+suffix)
                cameras.append(dict(name=sensor.get_name(), matrix=sensor.get_matrix().tolist(),
                                    resolution=sensor.get_resolution(),
                                    fov_degrees=sensor.get_perspective_angle(),
                                    perspective_mode=sensor.get_perspective_mode().name,
                                    near_clip_m=sensor.get_near_clipping_plane(),
                                    far_clip_m=sensor.get_far_clipping_plane()))
        report = dict(seed=seed, setup_demo_steps=len(demos[0]),
                      scope='Opaque fiducial at fixed state; no camera calibration changes',
                      rgb_change_threshold=5, magenta_channel_margin=30,
                      marker_diameter_m=.008, cameras=cameras, measurements=rows,
                      refresh_method=refresh, refresh_records=refresh_records,
                      rgb_render_mode_condition=rgb_render_mode,
                      caveats=['RGB change can include shadows; magenta support isolates the marker color.',
                               'Small or occluded marker support can be absent; report absence rather than inferring alignment.',
                               'Installed CoppeliaSim4.1 public parameter IDs do not expose passive/external-input or RGB-ignored flags; these remain unmeasured, not assumed false.',
                               'Diagnostic object geometry is not part of a recovery benchmark.'])
        (output/'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        env.shutdown()


if __name__ == '__main__':
    main()
