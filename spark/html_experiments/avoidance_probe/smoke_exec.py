"""End-to-end smoke test of the avoidance integration without an LLM or SAM3.

Per (task, state, arm): reset exactly as run_libero_pro.run_trial, settle, then build SPARK's detection map from the
simulator's geom segmentation (ground-truth masks; keypoint = median of the mask's world points, as SPARK's
centroid + median depth), take upstream's scripted plan (the --no-gemini path), and run the real LiberoExecutor
with cfg.avoidance off / on. Optionally (--distractor) a tall free object is moved onto the straight line between
the hand and the pick target first.

Records per episode: success (official predicate, read once at the end), robot contacts with objects other than the
pick / place targets (counted every env step), the avoidance records (trial_meta['avoidance']) and errors.

Usage: python smoke_exec.py OUT --tasks 1 2 --states 0 1 2 [--distractor]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np

from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, get_perturbation_suite, make_env
from spark_bench.libero_pro.avoidance.map_builder import backproject_depth
from spark_bench.libero_pro.bddl import get_task_prompts_for_suite
from spark_bench.libero_pro.executor import execute_on_libero
from spark_bench.libero_pro.perception.detect import _flip_render, _render_depth, get_camera_params
from spark_bench.libero_pro.planning import _scripted_plan
from spark_core.sam3 import ObjectDetection

ROBOT_PREFIXES = ('robot0_', 'gripper0_', 'mount0_')


def root_body(model, b: int) -> int:
    while b != 0 and int(model.body_parentid[b]) != 0:
        b = int(model.body_parentid[b])
    return b


def readable(body_name: str) -> str:
    """akita_black_bowl_1_main -> akita black bowl"""
    n = re.sub(r'_main$', '', body_name)
    n = re.sub(r'_\d+$', '', n)
    return n.replace('_', ' ')


def segmentation(env, cam, w, h):
    """(objid, objtype) per pixel from robosuite's own context, int32-decoded, flipped like SPARK's depth."""
    ctx = env.sim._render_context_offscreen
    ctx.render(width=w, height=h, camera_id=env.sim.model.camera_name2id(cam), segmentation=True)
    rgb = ctx.read_pixels(w, h, depth=False, segmentation=False).astype(np.int64)
    seg_img = rgb[..., 0] + rgb[..., 1] * 256 + rgb[..., 2] * 65536
    ngeom = ctx.scn.ngeom
    seg_img[seg_img >= ngeom + 1] = 0
    table = np.full((ngeom + 1, 2), -1, dtype=np.int64)
    for i in range(ngeom):
        g = ctx.scn.geoms[i]
        if g.segid != -1:
            table[g.segid + 1] = (g.objid, g.objtype)
    return table[seg_img][::-1].copy()


def gt_detections(env, cfg, depth, cam):
    """det_map {readable label: ObjectDetection} from the agentview geom segmentation."""
    model = env.sim.model._model
    seg = segmentation(env, 'agentview', cfg.cam_width, cfg.cam_height)
    geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    roots = np.full(seg.shape[:2], -1)
    gid = seg[..., 0]
    for g in np.unique(gid[geom]):
        roots[geom & (gid == g)] = root_body(model, int(model.geom_bodyid[int(g)]))
    det_map = {}
    for r in np.unique(roots[roots > 0]):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(r)) or ''
        if name.startswith(ROBOT_PREFIXES) or 'table' in name or not name:
            continue
        mask = roots == r
        if mask.sum() < 30:
            continue
        pts, idx = backproject_depth(np.where(mask, depth, 0.0), cam.pos, cam.mat, cam.fovy)
        if len(pts) < 30:
            continue
        ys, xs = np.nonzero(mask)
        d = ObjectDetection(label=readable(name), confidence=0.99, centroid_2d=(float(xs.mean()), float(ys.mean())),
                            mask_area=int(mask.sum()), position_3d=np.median(pts, axis=0), mask=mask,
                            camera='agentview')
        d.position_agentview = d.position_3d.copy()
        det_map[d.label] = d
    return det_map


def place_distractor(env, det_map, pick_label, ee_xy, keep=()):
    """Move a tall free object (wine bottle, else ketchup / bottle-like, else any other free object) onto the
    midpoint of the straight line from the hand to the pick target, never one of ``keep`` (the task's place
    target). Returns its body name or None."""
    model, data = env.sim.model._model, env.sim.data._data
    tgt = det_map.get(pick_label)
    if tgt is None:
        return None
    mid = 0.5 * (np.asarray(tgt.position_3d[:2]) + ee_xy)
    cands = []
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        b = int(model.jnt_bodyid[j])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ''
        if name.startswith(ROBOT_PREFIXES) or readable(name) == pick_label or readable(name) in keep:
            continue
        rank = 0 if 'wine_bottle' in name else 1 if any(k in name for k in ('bottle', 'ketchup', 'milk')) else 2
        cands.append((rank, j, name))
    if not cands:
        return None
    _, j, name = sorted(cands)[0]
    adr = int(model.jnt_qposadr[j])
    data.qpos[adr:adr + 2] = mid
    data.qpos[adr + 2] += 0.01
    data.qvel[int(model.jnt_dofadr[j]):int(model.jnt_dofadr[j]) + 6] = 0
    mujoco.mj_forward(model, data)
    return name


def run_episode(suite, t, st, arm, args, out):
    cfg = FairConfig(suite='goal', perturbation='task', avoidance=(arm == 'avoid'),
                     avoidance_log_dir=str(out / 'maps' / f't{t}_s{st}_{arm}') if args.log_maps else '')
    task = suite.get_task(t)
    bddl = suite.get_task_bddl_file_path(t)
    info = get_task_prompts_for_suite('libero_goal', t, task, bddl_path=bddl)
    env = make_env(bddl, cfg)
    model, data = env.sim.model._model, env.sim.data._data
    rec = {'task': t, 'state': st, 'arm': arm, 'instruction': info['instruction'],
           'pick': info.get('pick'), 'place': info.get('place')}
    try:
        init_states = suite.get_task_init_states(t)
        env.seed(st)
        env.reset()
        env.set_init_state(init_states[st % len(init_states)])
        for _ in range(10):
            env.step(np.zeros(7))
        obs, _, _, _ = env.step(np.zeros(7))
        cam = get_camera_params(env, 'agentview')
        depth = _render_depth(env, obs.get('agentview_depth'))
        det_map = gt_detections(env, cfg, depth, cam)
        pick = readable(str(info.get('pick') or 'none'))
        place = readable(str(info.get('place') or 'none'))
        site = [s for s in range(model.nsite) if 'grip_site' in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s) or '')][0]
        if args.distractor:
            from spark_bench.libero_pro.primitives._common import fuzzy_get_det
            pd = fuzzy_get_det(det_map, pick)
            key = next((k for k, v in det_map.items() if v is pd), pick)
            rec['distractor'] = place_distractor(env, det_map, key, data.site_xpos[site][:2].copy(), keep=(place,))
            for _ in range(20):
                obs, _, _, _ = env.step(np.zeros(7))
            depth = _render_depth(env, obs.get('agentview_depth'))
            det_map = gt_detections(env, cfg, depth, cam)
        wcam = get_camera_params(env, 'robot0_eye_in_hand')
        wdepth = _render_depth(env, obs.get('robot0_eye_in_hand_depth'))
        labels = list(det_map.keys())
        score = _scripted_plan(labels, pick, place, info['instruction'], det_map=det_map)
        rec['score'] = score
        rec['labels'] = labels
        # robot-object contact counter, every env step, excluding the pick and place targets
        from spark_bench.libero_pro.primitives._common import fuzzy_get_det
        keep_out = set()
        for lbl in (pick, place):
            d = fuzzy_get_det(det_map, lbl)
            if d is not None:
                keep_out.add(d.label)
        robot_body = np.array([(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root_body(model, b)) or '')
                               .startswith(ROBOT_PREFIXES) for b in range(model.nbody)])
        label_of_root = {b: readable(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or '') for b in range(model.nbody)}
        contacts = {'steps': 0, 'by_object': {}}
        orig_step = env.step

        def step(action):
            r = orig_step(action)
            hit = set()
            for i in range(data.ncon):
                c = data.contact[i]
                b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
                for rb, ob in ((b1, b2), (b2, b1)):
                    if robot_body[rb] and not robot_body[ob]:
                        lbl = label_of_root.get(root_body(model, ob), '')
                        if lbl and 'table' not in lbl and lbl not in keep_out and ob != 0:
                            hit.add(lbl)
            if hit:
                contacts['steps'] += 1
                for h in hit:
                    contacts['by_object'][h] = contacts['by_object'].get(h, 0) + 1
            return r
        env.step = step
        tm = {'trial': st}
        t0 = time.time()
        execute_on_libero(env, score, det_map, cfg, sam3=None, depth=depth, cam_pos=cam.pos, cam_mat=cam.mat,
                          cam_fovy=cam.fovy, cam_w=cfg.cam_width, cam_h=cfg.cam_height,
                          instruction=info['instruction'], prompts_for_refresh=[], trial_meta=tm,
                          wrist_depth=wdepth, wrist_cam=wcam)
        env.step = orig_step
        for _ in range(20):
            env.step(np.zeros(7))
        rec.update(success=bool(env.check_success()), wall_s=round(time.time() - t0, 1),
                   sim_steps=int(env.env.timestep), contacts=contacts,
                   avoidance=tm.get('avoidance', []), avoidance_maps=tm.get('avoidance_maps', []),
                   scene_abort=tm.get('scene_abort'), grasp_outcomes=tm.get('grasp_outcomes'))
    except Exception as e:  # noqa: BLE001
        rec.update(success=False, error=repr(e), tb=traceback.format_exc()[-2000:])
    finally:
        env.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--tasks', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--states', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--arms', nargs='+', default=['base', 'avoid'])
    ap.add_argument('--distractor', action='store_true')
    ap.add_argument('--log-maps', action='store_true')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('SPARK_NO_ORACLE', '1')
    suite = ProSuite('libero_goal', get_perturbation_suite('libero_goal', 'task'))
    recs = []
    for t in args.tasks:
        for st in args.states:
            for arm in args.arms:
                r = run_episode(suite, t, st, arm, args, out)
                recs.append(r)
                av = r.get('avoidance', [])
                print(json.dumps({'task': t, 'state': st, 'arm': arm, 'success': r.get('success'),
                                  'contact_steps': (r.get('contacts') or {}).get('steps'),
                                  'contacts': (r.get('contacts') or {}).get('by_object'),
                                  'distractor': r.get('distractor'), 'n_planned': len(av),
                                  'found': [a.get('path_found') for a in av],
                                  'plan_s': [a.get('plan_time_s') for a in av],
                                  'abort': r.get('scene_abort'), 'error': r.get('error'),
                                  'instruction': r.get('instruction')}, default=str), flush=True)
                (out / 'smoke.json').write_text(json.dumps(recs, indent=1, default=str))
    for arm in args.arms:
        rs = [r for r in recs if r['arm'] == arm]
        print(f"[{arm}] success {sum(r.get('success', False) for r in rs)}/{len(rs)}  "
              f"contact steps {sum((r.get('contacts') or {}).get('steps', 0) for r in rs)}  "
              f"errors {sum(1 for r in rs if r.get('error'))}")


if __name__ == '__main__':
    main()
