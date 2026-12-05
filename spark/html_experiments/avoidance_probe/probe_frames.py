"""Avoidance-map probe on real LIBERO-PRO frames (spec step 2: verify target removal, table removal, self-filter).

For each (task, development state): reset exactly as run_libero_pro.run_trial does, settle 10 steps, then take
SPARK's own agentview + wrist depth (detect._render_depth, get_camera_params) and the simulator's exact geom
segmentation (mujoco.Renderer). Masks here are ground truth, not SAM3 (an upper bound on mask quality); a second
pass erodes them by --erode px to imitate looser SAM3 edges.

Per frame set it builds the AvoidanceMap for several targets and records, by ground-truth label of every kept
obstacle point:
  * robot leak     robot points that survive the self-filter (sweep of robot_filter_radius)
  * table leak     table points that survive table removal; fitted vs. true table height
  * target leak    target points that survive target-mask removal (exact and eroded masks)
  * start          whether the end-effector's own voxel is blocked at the home pose
  * plan           EE -> target keypoint (mask centroid + median depth, as SPARK), found / reason / time / clearance,
                   and whether the straight line would hit an obstacle
Writes summary.json, per-case .npz logs and debug figures.

Usage: python probe_frames.py OUT_DIR --tasks 0 3 5 --states 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, get_perturbation_suite, make_env
from spark_bench.libero_pro.avoidance import (AvoidanceConfig, AvoidanceMapBuilder, CameraFrame, PathPlanner,
                                              backproject_depth)
from spark_bench.libero_pro.avoidance.viz import plot_avoidance, save_node_log
from spark_bench.libero_pro.motion import find_ee_site
from spark_bench.libero_pro.perception.detect import _render_depth, get_camera_params

CAMS = ('agentview', 'robot0_eye_in_hand')
ROBOT_PREFIXES = ('robot0_', 'gripper0_', 'mount0_')


def robot_skeleton(model, data):
    """Points along the arm and hand (as voxposer_libero.env.robot_skeleton)."""
    ids = [b for b in range(model.nbody)
           if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or '').startswith(
               ('robot0_link', 'robot0_right_hand', 'gripper0'))
           and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) != 'robot0_link0']
    p = data.xpos[ids]
    t = np.linspace(0, 1, 8)[:, None, None]
    return ((1 - t) * p[:-1][None] + t * p[1:][None]).reshape(-1, 3)


def root_label(model, geom_id: int) -> str:
    """Name of the geom's top-level body (child of the world body); 'world' for world geoms."""
    b = int(model.geom_bodyid[geom_id])
    while b != 0 and int(model.body_parentid[b]) != 0:
        b = int(model.body_parentid[b])
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f'body{b}' if b else 'world'


def kind_of(label: str) -> str:
    if label.startswith(ROBOT_PREFIXES):
        return 'robot'
    if 'table' in label:
        return 'table'
    if label == 'world' or 'floor' in label or 'wall' in label:
        return 'world'
    return 'object'


def render_segmentation(env, cam, w, h):
    """(objid, objtype) per pixel from robosuite's own offscreen context (a second GL context corrupts the
    readback). Decoded here in int32: robosuite 1.4.1's decoder multiplies uint8 by 256, which overflows under
    NumPy 2. Same vertical flip as SPARK's depth (_flip_render)."""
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


def capture(env, cfg):
    """SPARK's depth + camera per camera, and the ground-truth segmentation aligned with it."""
    model, data = env.sim.model._model, env.sim.data._data
    mujoco.mj_forward(model, data)
    out = []
    for cam in CAMS:
        _, raw = env.sim.render(width=cfg.cam_width, height=cfg.cam_height, camera_name=cam, depth=True)
        depth = _render_depth(env, raw)
        cp = get_camera_params(env, cam)
        seg = render_segmentation(env, cam, cfg.cam_width, cfg.cam_height)
        out.append(dict(name=cam, depth=depth, seg=seg, cam=cp))
    return out


def label_images(model, shots):
    """Per shot: integer label image (index into `names`, -1 = background) from the geom segmentation."""
    names: list[str] = []
    cache: dict[int, int] = {}
    for s in shots:
        ids, types = s['seg'][..., 0], s['seg'][..., 1]
        lab = np.full(ids.shape, -1, dtype=int)
        geom = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        for g in np.unique(ids[geom]):
            if g not in cache:
                n = root_label(model, int(g))
                if n not in names:
                    names.append(n)
                cache[g] = names.index(n)
            lab[geom & (ids == g)] = cache[g]
        s['lab'] = lab
    return names


def gt_point_labels(builder, shots):
    """Ground-truth label index of every fused point, in builder.points order (replicates fuse())."""
    labs = []
    for s in shots:
        _, idx = backproject_depth(s['depth'], s['cam'].pos, s['cam'].mat, s['cam'].fovy)
        labs.append(s['lab'].reshape(-1)[idx])
    allpts = np.concatenate([backproject_depth(s['depth'], s['cam'].pos, s['cam'].mat, s['cam'].fovy)[0]
                             for s in shots])
    lab = np.concatenate(labs)
    inside = np.all((allpts >= builder.bounds_min) & (allpts < builder.bounds_max), axis=1)
    assert inside.sum() == len(builder.points)
    return lab[inside]


def keypoint(builder, label):
    """SPARK-style keypoint: centroid of the label's fused points (stands in for mask centroid + median depth)."""
    m = builder._mask_of([label])
    if m.sum() < 20:
        return None
    p = builder.points[m]
    return np.r_[np.median(p[:, :2], axis=0), np.median(p[:, 2])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--suite', default='libero_goal')
    ap.add_argument('--perturbation', default='task')
    ap.add_argument('--tasks', type=int, nargs='+', default=[0, 3, 5])
    ap.add_argument('--states', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--erode', type=int, default=2)
    ap.add_argument('--max-targets', type=int, default=4)
    ap.add_argument('--resolution', type=int, default=100)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('SPARK_NO_ORACLE', '1')

    cfg = FairConfig()
    suite = ProSuite(args.suite, get_perturbation_suite(args.suite, args.perturbation))
    acfg = AvoidanceConfig(voxel_resolution=(args.resolution,) * 3)
    planner = PathPlanner(acfg)
    summary = []
    for t in args.tasks:
        task = suite.get_task(t)
        env = make_env(suite.get_task_bddl_file_path(t), cfg)
        init_states = suite.get_task_init_states(t)
        model, data = env.sim.model._model, env.sim.data._data
        ee_site = find_ee_site(model)
        for st in args.states:
            env.seed(st)
            env.reset()
            env.set_init_state(init_states[st % len(init_states)])
            for _ in range(10):
                env.step(np.zeros(7))
            shots = capture(env, cfg)
            names = label_images(model, shots)
            kinds = {n: kind_of(n) for n in names}
            objects = [n for n in names if kinds[n] == 'object']
            rec = {'task': t, 'state': st, 'instruction': task.language, 'labels': kinds}
            # true table top: highest z of table-labelled points in the agentview
            tab_idx = [i for i, n in enumerate(names) if kinds[n] == 'table']
            a = shots[0]
            pa, ia = backproject_depth(a['depth'], a['cam'].pos, a['cam'].mat, a['cam'].fovy)
            la = a['lab'].reshape(-1)[ia]
            tab_pts = pa[np.isin(la, tab_idx)]
            rec['table_z_true_median'] = float(np.median(tab_pts[:, 2])) if len(tab_pts) else None
            # segmentation/depth alignment: table-labelled agentview pixels must lie on the table plane (a flipped
            # or shifted mask puts them on objects, walls or the floor)
            rec['seg_align_table_frac_within_1cm'] = (float(np.mean(np.abs(tab_pts[:, 2] - np.median(tab_pts[:, 2]))
                                                                    < 0.01)) if len(tab_pts) else None)

            def frames(erode=0):
                from scipy.ndimage import binary_erosion
                fr = []
                for s in shots:
                    masks = {}
                    for n in objects:
                        m = s['lab'] == names.index(n)
                        if erode:
                            m = binary_erosion(m, iterations=erode)
                        if m.any():
                            masks[n] = m
                    fr.append(CameraFrame(depth=s['depth'], cam_pos=s['cam'].pos, cam_mat=s['cam'].mat,
                                          fovy=s['cam'].fovy, masks=masks, name=s['name']))
                return fr

            b = AvoidanceMapBuilder(acfg).fuse(frames())
            gl = gt_point_labels(b, shots)
            gkind = np.array([kinds[names[i]] if i >= 0 else 'none' for i in gl])
            rec['table_z_fit'] = float(b.table_z)
            rec['n_points'] = int(len(b.points))
            skel = robot_skeleton(model, data)
            ee = data.site_xpos[ee_site].copy()

            # self-filter sweep (avoid all, no target)
            sweep = {}
            r_default = b.cfg.robot_filter_radius
            for r in (0.0, 0.04, 0.06, 0.09):
                b.cfg.robot_filter_radius = r
                keep = b.obstacle_points(robot_points=skel if r > 0 else None, return_mask=True)
                sweep[str(r)] = {'robot_kept': int((keep & (gkind == 'robot')).sum()),
                                 'robot_total': int((gkind == 'robot').sum()),
                                 'object_kept': int((keep & (gkind == 'object')).sum()),
                                 'table_kept': int((keep & (gkind == 'table')).sum()),
                                 'world_kept': int((keep & (gkind == 'world')).sum())}
            b.cfg.robot_filter_radius = r_default   # b.cfg is acfg: restore from the saved value, not from itself
            rec['self_filter_sweep'] = sweep
            amap0 = b.build(robot_points=skel)
            rec['ee'] = ee.round(4).tolist()
            rec['ee_blocked_at_home'] = bool(amap0.is_blocked(ee))
            rec['ee_clearance_at_home'] = float(amap0.clearance(ee))

            b_er = AvoidanceMapBuilder(acfg).fuse(frames(erode=args.erode))
            cases = []
            for tgt in objects[:args.max_targets]:
                kp = keypoint(b, tgt)
                if kp is None:
                    continue
                ti = names.index(tgt)
                keep = b.obstacle_points(target_labels=[tgt], robot_points=skel, return_mask=True)
                keep_er = b_er.obstacle_points(target_labels=[tgt], robot_points=skel, return_mask=True)
                amap = b.build(target_labels=[tgt], robot_points=skel)
                t0 = time.perf_counter()
                res = planner.plan(ee, kp, amap)
                straight = ee + np.linspace(0, 1, 200)[:, None] * (kp + [0, 0, acfg.approach_dist] - ee)
                c = {'target': tgt, 'keypoint': kp.round(4).tolist(),
                     'target_points': int((gl == ti).sum()),
                     'target_leak': int((keep & (gl == ti)).sum()),
                     'target_leak_eroded': int((keep_er & (gl == ti)).sum()),
                     'robot_leak': int((keep & (gkind == 'robot')).sum()),
                     'table_leak': int((keep & (gkind == 'table')).sum()),
                     'straight_line_blocked': bool(np.any(amap.is_blocked(straight))),
                     'map': amap.summary(), 'plan': res.log(), 'wall_s': round(time.perf_counter() - t0, 3)}
                cases.append(c)
                tag = f't{t}_s{st}_{tgt}'
                save_node_log(str(out / 'logs' / f'{tag}.npz'), amap, res, **{k: c[k] for k in ('target', 'keypoint')})
                plot_avoidance(amap, res.waypoints if res.path_found else None, start=ee, goal=kp,
                               points=b.points[keep], out=str(out / 'figs' / f'{tag}.png'),
                               title=f'task {t} state {st}: target {tgt} | {res.reason or "path found"} | '
                                     f'{res.plan_time_s:.2f}s')
            rec['cases'] = cases
            # one top-down figure of every fused point coloured by ground-truth kind, kept vs removed
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                keep = b.obstacle_points(target_labels=[objects[0]] if objects else [], robot_points=skel,
                                         return_mask=True)
                fig, axs = plt.subplots(1, 3, figsize=(18, 6))
                for ax, (title, sel) in zip(axs, [('all fused points', np.ones(len(keep), bool)),
                                                  ('kept as obstacles', keep), ('removed', ~keep)]):
                    for k, col in [('table', '0.75'), ('world', 'k'), ('robot', 'tab:red'), ('object', 'tab:blue'),
                                   ('none', 'tab:orange')]:
                        m = sel & (gkind == k)
                        ax.scatter(b.points[m, 0], b.points[m, 1], s=0.2, c=col, label=f'{k} ({m.sum()})')
                    ax.set_title(title); ax.set_aspect('equal'); ax.legend(markerscale=20, fontsize=7)
                fig.suptitle(f'task {t} state {st} (target {objects[0] if objects else "-"}): ground-truth kinds')
                (out / 'figs').mkdir(exist_ok=True)
                fig.savefig(out / 'figs' / f't{t}_s{st}_kinds.png', dpi=100, bbox_inches='tight')
                plt.close(fig)
            except Exception as e:  # noqa: BLE001
                rec['kinds_fig_error'] = repr(e)
            summary.append(rec)
            print(json.dumps({k: rec[k] for k in ('task', 'state', 'table_z_fit', 'table_z_true_median',
                                                   'ee_blocked_at_home', 'seg_align_table_frac_within_1cm')}), flush=True)
            for c in cases:
                print('   ', c['target'], 'leak t/te/r/tab =', c['target_leak'], c['target_leak_eroded'],
                      c['robot_leak'], c['table_leak'], '| plan', c['plan'], flush=True)
            (out / 'summary.json').write_text(json.dumps(summary, indent=1))
        env.close()
    print('[probe] done', out)


if __name__ == '__main__':
    main()
