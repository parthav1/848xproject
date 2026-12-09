"""Run in 848x after sourcing .cache/spark-avoidance-env.sh. No model calls."""
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, make_env
from spark_bench.libero_pro.executor import LiberoExecutor
from spark_bench.libero_pro.perception.detect import _render_depth, get_camera_params


OUT = Path(os.environ.get('TRANSIT_OUTPUT', Path(__file__).resolve().parent / 'across-bottle'))
BOTTLE = 'wine_bottle_1_main'


def run(suite, planned):
    cfg = FairConfig(cam_width=256, cam_height=192, avoidance=planned)
    env = make_env(suite.get_task_bddl_file_path(1), cfg)
    arm = 'map-on' if planned else 'direct'
    try:
        env.seed(0)
        env.reset()
        env.set_init_state(suite.get_task_init_states(1)[0])
        # Rendering both cameras on every controller step is unnecessary for
        # fixed-map transits. Capture native camera images explicitly at the planning pose.
        cameras = [x for x in env.env._observables if x.endswith(('_image', '_depth'))]
        def cameras_enabled(enabled):
            for key in cameras:
                env.env.modify_observable(key, 'enabled', enabled)
        cameras_enabled(False)
        for _ in range(11):
            env.step(np.zeros(7))
        sim = env.sim
        model, data = sim.model._model, sim.data._data
        bid = model.body(BOTTLE).id
        initial_bottle = data.xpos[bid].copy()
        # Place the empty, open hand on one side of the original bottle, then
        # request the same low transit across its position in both controllers.
        low = initial_bottle + np.array([0.14, 0., 0.115])
        target = low + np.array([-0.28, 0., 0.])
        setup = LiberoExecutor(env, cfg, {})
        setup._move_to(low + [0., 0., 0.15], True)
        setup._move_to(low, True)
        obs, *_ = env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
        state = np.r_[data.qpos, data.qvel].copy()
        if np.linalg.norm(initial_bottle - data.xpos[bid]) > 0.002:
            raise RuntimeError('Setup displaced the test bottle')
        camera = get_camera_params(env, 'agentview')
        wrist = get_camera_params(env, 'robot0_eye_in_hand')
        meta = {}
        rgb, depth = sim.render(width=256, height=192, camera_name='agentview', depth=True)
        _, wrist_depth = sim.render(width=256, height=192, camera_name='robot0_eye_in_hand', depth=True)
        ex = LiberoExecutor(env, cfg, {}, depth=_render_depth(env, depth),
                            cam_pos=camera.pos, cam_mat=camera.mat, cam_fovy=camera.fovy,
                            wrist_depth=_render_depth(env, wrist_depth),
                            wrist_cam=wrist, trial_meta=meta)
        initial_hand = ex._ee()
        Image.fromarray(rgb[::-1]).save(OUT / (arm + '-start.png'))
        geometry = np.array(model.geom_bodyid)
        robot = np.array([model.body(b).name.startswith(('robot0_', 'gripper0_', 'mount0_'))
                          for b in range(model.nbody)])
        contact_names = set()
        steps = hits = 0
        raw_step = sim.step
        distances = []
        trace = []

        def physics_step(*args, **kwargs):
            nonlocal steps, hits
            result = raw_step(*args, **kwargs)
            steps += 1
            hit = False
            for c in data.contact[:data.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                b1, b2 = geometry[[g1, g2]]
                if (b1 == bid and robot[b2]) or (b2 == bid and robot[b1]):
                    contact_names.add(tuple(sorted([model.geom(g1).name, model.geom(g2).name])))
                    hit = True
            hits += int(hit)
            distances.append(np.linalg.norm(data.xpos[bid] - initial_bottle))
            if steps % 10 == 0 or hit:
                trace.append([steps, *data.site_xpos[ex.ee_site], *data.xpos[bid], int(hit)])
            return result

        raw_control_step = env.step
        frames = OUT / (arm + '-frames')
        frames.mkdir(exist_ok=True)
        control_steps = 0

        def save_frame():
            image = sim.render(width=320, height=240, camera_name='agentview')
            Image.fromarray(image[::-1]).save(frames / f'{control_steps:04d}.jpg', quality=91)

        def control_step(action):
            nonlocal control_steps
            result = raw_control_step(action)
            control_steps += 1
            if control_steps % 4 == 0:
                save_frame()
            return result

        save_frame()
        env.step = control_step
        sim.step = physics_step
        error = ex._transit(target, True, steps=200)
        move_steps = steps
        transit_hits = hits
        for _ in range(20):
            obs, *_ = env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
        save_frame()
        Image.fromarray(sim.render(width=256, height=192, camera_name='agentview')[::-1]).save(OUT / (arm + '-end.png'))
        env.step = raw_control_step
        sim.step = raw_step
        stage_error = float(np.linalg.norm(initial_hand - low))
        if stage_error > 0.01 or error > 0.01:
            raise RuntimeError(f"Missed stage or endpoint tolerance: {stage_error:.4f}, {error:.4f}")
        np.savetxt(OUT / (arm + '-trace.csv'), trace, delimiter=',',
                   header='physics_step,hand_x,hand_y,hand_z,bottle_x,bottle_y,bottle_z,robot_bottle_contact',
                   comments='')
        rec = dict(arm=arm, task=1, state=0, bottle_initial=initial_bottle.tolist(),
                   bottle_final=data.xpos[bid].tolist(), start=initial_hand.tolist(), target=target.tolist(),
                   end_hand=ex._ee().tolist(), error_m=error, transit_physics_steps=move_steps,
                   observed_physics_steps=steps, contact_physics_steps=hits, transit_contact_physics_steps=transit_hits, holding_contact_physics_steps=hits-transit_hits, geom_pairs=sorted(contact_names),
                   peak_bottle_displacement_m=max(distances), map=meta.get('avoidance', []))
        print(json.dumps(rec), flush=True)
        return rec, state
    finally:
        env.close()


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    suite = ProSuite('libero_goal', 'libero_goal_task')
    base, base_state = run(suite, False)
    avoid, avoid_state = run(suite, True)
    diff = float(np.max(np.abs(base_state - avoid_state)))
    assert diff < 1.e-8, diff
    (OUT / 'measurement.json').write_text(json.dumps(dict(
        setup='Scripted open-hand transit across unmodified wine bottle, no held object or language task. Native external and wrist depth, no object masks, labeled obstacles or API calls.',
        max_initial_qpos_qvel_difference=diff, direct=base, map_on=avoid), indent=2) + '\n')
