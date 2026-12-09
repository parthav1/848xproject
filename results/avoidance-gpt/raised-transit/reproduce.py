"""Matched SPARK transit comparison using the existing 28 cm crossing fixture."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, make_env
from spark_bench.libero_pro.avoidance.config import default_workspace
from spark_bench.libero_pro.executor import LiberoExecutor
from spark_bench.libero_pro.perception.detect import _render_depth, get_camera_params

OUTPUT = Path(__file__).resolve().parent
LIFT_M = 0.20
TABLE_Z_M = 0.90105
OPEN = np.array([0., 0., 0., 0., 0., 0., -1.])
BOTTLE = 'wine_bottle_1_main'


def tilt_deg(data, body):
    return float(np.rad2deg(np.arccos(np.clip(data.xmat[body, 8], -1., 1.))))


def run(suite, state, arm, out):
    cfg = FairConfig(cam_width=256, cam_height=192, avoidance=arm == 'map')
    env = make_env(suite.get_task_bddl_file_path(1), cfg)
    try:
        env.seed(state)
        env.reset()
        env.set_init_state(suite.get_task_init_states(1)[state])
        for key in env.env._observables:
            if key.endswith(('_image', '_depth')):
                env.env.modify_observable(key, 'enabled', False)
        for _ in range(11):
            env.step(np.zeros(7))
        sim = env.sim
        model, data = sim.model._model, sim.data._data
        body = model.body(BOTTLE).id
        bottle_start = data.xpos[body].copy()
        stage = bottle_start + [0.14, 0., 0.115]
        target = stage + [-0.28, 0., 0.]
        setup = LiberoExecutor(env, cfg, {})
        setup._move_to(stage + [0., 0., 0.15], True)
        setup._move_to(stage, True)
        env.step(OPEN)
        start_state = np.r_[data.qpos, data.qvel].copy()
        setup_shift = float(np.linalg.norm(data.xpos[body] - bottle_start))
        cam = get_camera_params(env, 'agentview')
        wrist = get_camera_params(env, 'robot0_eye_in_hand')
        _, depth = sim.render(width=256, height=192, camera_name='agentview', depth=True)
        _, wrist_depth = sim.render(width=256, height=192, camera_name='robot0_eye_in_hand', depth=True)
        meta = {}
        ex = LiberoExecutor(env, cfg, {}, depth=_render_depth(env, depth), cam_pos=cam.pos,
                            cam_mat=cam.mat, cam_fovy=cam.fovy, wrist_depth=_render_depth(env, wrist_depth),
                            wrist_cam=wrist, trial_meta=meta)
        start = ex._ee().copy()
        stage_error = float(np.linalg.norm(start - stage))
        start_tilt = tilt_deg(data, body)
        requested_z = min(max(start[2], target[2]) + LIFT_M, default_workspace(TABLE_Z_M)[1][2])
        record = dict(state=state, arm=arm, target_m=target.tolist(), start_hand_m=start.tolist(),
                      start_hash=hashlib.sha256(start_state.tobytes()).hexdigest(),
                      setup_max_allowed_shift_m=0.002, stage_error_m=stage_error,
                      setup_bottle_shift_m=setup_shift, start_bottle_tilt_deg=start_tilt)
        if setup_shift > 0.002 or stage_error > 0.01:
            return dict(record, valid_stage=False, clean_reach=False), start_state

        raw_step = sim.step
        geometry = np.array(model.geom_bodyid)
        robot = np.array([model.body(i).name.startswith(('robot0_', 'gripper0_', 'mount0_'))
                          for i in range(model.nbody)])
        pairs = Counter()
        contacts = []
        trace = []
        def physics_step(*a, **kw):
            result = raw_step(*a, **kw)
            hit = False
            for c in data.contact[:data.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                b1, b2 = geometry[[g1, g2]]
                if (b1 == body and robot[b2]) or (b2 == body and robot[b1]):
                    hit = True
                    pairs[tuple(sorted((model.geom(g1).name, model.geom(g2).name)))] += 1
            contacts.append(hit)
            trace.append([len(contacts), *data.site_xpos[ex.ee_site], *data.xpos[body], tilt_deg(data, body), int(hit)])
            return result

        frames = out / 'frames'
        controls = 0
        # Save camera frames on the original fixture only.
        if state == 0:
            frames.mkdir(exist_ok=True)
        def save_frame():
            image = sim.render(width=320, height=240, camera_name='agentview')
            Image.fromarray(image[::-1]).save(frames / f'{controls:04d}.jpg', quality=91)
        raw_control = env.step
        def control_step(action):
            nonlocal controls
            result = raw_control(action)
            controls += 1
            if state == 0 and controls % 4 == 0:
                save_frame()
            return result

        if state == 0:
            save_frame()
        env.step = control_step
        sim.step = physics_step
        try:
            intermediate_errors = []
            if arm == 'raised':
                for point in ([start[0], start[1], requested_z], [target[0], target[1], requested_z]):
                    intermediate_errors.append(float(ex._move_to(np.asarray(point), True, steps=200)))
            error = float(ex._transit(target, True, steps=200))
            move_steps = len(trace)
            transit_controls = controls
            endpoint = ex._ee().copy()
            for _ in range(20):
                env.step(OPEN)
            if state == 0:
                save_frame()
        finally:
            sim.step = raw_step
            env.step = raw_control
        with (out / 'trace.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['step','hand_x','hand_y','hand_z','bottle_x','bottle_y','bottle_z','bottle_tilt_deg','bottle_contact'])
            writer.writerows(trace)
        observations = np.array(trace)
        peak_shift = np.linalg.norm(observations[:, 4:7] - bottle_start, axis=1).max()
        return dict(record, valid_stage=True, clean_reach=bool(error <= 0.01 and not any(contacts)),
                    goal_error_m=error, end_of_move_hand_m=endpoint.tolist(),
                    transit_controls=transit_controls, physics_step_s=float(model.opt.timestep),
                    transit_physics_steps=move_steps, physics_steps_with_bottle_contact=sum(contacts),
                    contact_during_hold_steps=sum(contacts[move_steps:]), contact_geometry_pairs=[list(p) for p in pairs],
                    peak_bottle_displacement_m=float(peak_shift), final_bottle_tilt_deg=tilt_deg(data, body),
                    peak_bottle_tilt_deg=float(observations[:, 7].max()), requested_height_m=requested_z if arm=='raised' else None,
                    waypoint_errors_m=intermediate_errors, avoidance=meta.get('avoidance', [])), start_state
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=int, required=True)
    parser.add_argument('--arms', nargs='+', choices=('direct', 'map', 'raised'), default=['direct','map','raised'])
    args = parser.parse_args()
    suite = ProSuite('libero_goal', 'libero_goal_task')
    ref = None
    for arm in args.arms:
        out = OUTPUT / f'state-{args.state}' / arm
        out.mkdir(parents=True, exist_ok=True)
        record, start = run(suite, args.state, arm, out)
        ref = start if ref is None else ref
        record['max_initial_qpos_qvel_diff'] = float(np.abs(ref - start).max())
        if record['max_initial_qpos_qvel_diff'] > 1e-8:
            raise ValueError('Paired starts differ')
        (out / 'measurement.json').write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record), flush=True)
