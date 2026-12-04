"""Runtime integration of temporal geometric & adaptive placement verification for SPARK.

Supports four configurable FairConfig.verify_placed_mode behaviors:
  - 'original'      (B0): official 2D XY footprint check in conditions.py (untouched).
  - 'vlm'           (B1): single-shot VLM placement check via local planner LLMClient.
  - 'geom_temporal' (B2): single-shot temporal 3D geometric verifier (no settling/re-obs/VLM).
  - 'adaptive'    (Ours): bounded settling + temporal 3D geometric verifier + 2nd-obs
                          confirmation / re-observation + bounded VLM fallback.

Zero simulator ground truth or task success predicates are ever consulted during verification
or recovery decisions.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

import numpy as np
from PIL import Image

from spark_bench.libero_pro.motion import sim_step
from spark_bench.libero_pro.perception import redetect_agentview, redetect_wrist
from spark_bench.libero_pro.perception.relation_verifier import (
    VerifierConfig,
    parse_relation,
    verify_observation,
)
from spark_bench.libero_pro.primitives._common import mask_points_3d
from spark_core import sim_detect
from spark_core.llm import LLMClient


_VLM_CLIENT: Optional[LLMClient] = None


def _get_vlm_client() -> LLMClient:
    global _VLM_CLIENT
    if _VLM_CLIENT is None:
        _VLM_CLIENT = LLMClient(llm_backend='openai', temperature=0.0)
    return _VLM_CLIENT


def _cam_intrinsics_K(fovy_deg: float, w: int, h: int) -> np.ndarray:
    f = float(h) / (2.0 * np.tan(np.deg2rad(float(fovy_deg)) / 2.0))
    return np.array([
        [f, 0.0, float(w) / 2.0],
        [0.0, f, float(h) / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _serialize_det_list(dets, depth, cam, w: int, h: int, prefix: str,
                        obj_phrases: set[str], cont_phrases: set[str],
                        rename_map: dict[str, str], npz_dict: dict[str, np.ndarray]) -> list[dict]:
    out = []
    for i, d in enumerate(dets or []):
        concept = rename_map.get(d.label, d.label)
        if concept in obj_phrases or d.label in obj_phrases:
            role = 'obj'
        elif concept in cont_phrases or d.label in cont_phrases:
            role = 'container'
        else:
            role = 'other'
        mask = getattr(d, 'mask', None)
        pts = np.empty((0, 3), dtype=np.float32)
        if mask is not None and depth is not None and cam is not None:
            pts_bp = sim_detect.backproject_mask(
                np.asarray(mask), depth, cam.pos, cam.mat, cam.fovy, w, h
            )
            if pts_bp is not None and len(pts_bp) > 0:
                pts = np.asarray(pts_bp, dtype=np.float32)
        mk = f'{prefix}_det_{i}_mask'
        pk = f'{prefix}_det_{i}_pts3d'
        npz_dict[mk] = np.asarray(mask, dtype=np.uint8) if mask is not None else np.zeros((0, 0), dtype=np.uint8)
        npz_dict[pk] = pts
        pos3d = getattr(d, 'position_3d', None)
        out.append({
            'idx': i,
            'label': str(d.label),
            'concept_label': str(concept),
            'role': role,
            'confidence': float(d.confidence),
            'mask_area': int(getattr(d, 'mask_area', 0)),
            'centroid_2d': [float(x) for x in d.centroid_2d] if getattr(d, 'centroid_2d', None) is not None else None,
            'bbox': [float(x) for x in d.bbox] if getattr(d, 'bbox', None) is not None else None,
            'depth_meters': float(getattr(d, 'depth_meters', 0.0)),
            'position_3d': [float(x) for x in pos3d] if pos3d is not None else None,
            'obb_minor_m': float(getattr(d, 'obb_minor_m', 0.0)),
            'aspect_ratio': float(getattr(d, 'aspect_ratio', 1.0)),
            'n_pts3d': int(len(pts)),
            'pts_finite_ok': bool(len(pts) == 0 or np.all(np.isfinite(pts))),
            'npz_mask_key': mk,
            'npz_pts_key': pk,
        })
    return out


def capture_pre_place_snapshot(ex) -> None:
    """Capture unoccluded render-only pre-placement agentview detections right before placement motion."""
    if getattr(ex, 'sam3', None) is None:
        return
    prompts = list(getattr(ex, 'prompts_for_refresh', None) or (getattr(ex, 'det_map', None) or {}).keys())
    if not prompts:
        return
    try:
        fresh = redetect_agentview(
            ex.env, ex.sam3, prompts, ex.cfg, all_instances=True, render_only=True,
        )
    except Exception as e:  # noqa: BLE001
        ex.trial_meta.setdefault('pc_errors', []).append(f'pre_place:{e!r}'[:120])
        return
    if fresh is None:
        return
    w, h = int(ex.cfg.cam_width), int(ex.cfg.cam_height)
    rename_map = dict(getattr(ex.cfg, '_mp_phrase_to_concept', None) or {})
    entries = []
    for i, d in enumerate(fresh.dets or []):
        mask = getattr(d, 'mask', None)
        pts = np.empty((0, 3), dtype=np.float32)
        if mask is not None and fresh.depth is not None and fresh.cam is not None:
            pts_bp = sim_detect.backproject_mask(
                np.asarray(mask), fresh.depth, fresh.cam.pos, fresh.cam.mat, fresh.cam.fovy, w, h
            )
            if pts_bp is not None and len(pts_bp) > 0:
                pts = np.asarray(pts_bp, dtype=np.float32)
        pos3d = getattr(d, 'position_3d', None)
        entries.append({
            'idx': i,
            'label': str(d.label),
            'concept_label': str(rename_map.get(d.label, d.label)),
            'confidence': float(d.confidence),
            'position_3d': [float(x) for x in pos3d] if pos3d is not None else None,
            'pts3d': pts,
            'n_pts3d': int(len(pts)),
        })
    ex._pre_place_snapshot = {
        'step': sim_step(getattr(ex, 'env', None)),
        'entries': entries,
    }


def _step_settle(ex, n_steps: int) -> int:
    """Execute bounded normal controller zero-action steps counting toward episode budget."""
    steps_done = 0
    for _ in range(max(0, int(n_steps))):
        try:
            ex.env.step(np.zeros(7))
            steps_done += 1
        except Exception as e:  # noqa: BLE001
            ex.trial_meta.setdefault('pc_errors', []).append(f'settle:{e!r}'[:120])
            break
    return steps_done


def _capture_observation_packet(ex, obj: str, container: str, params: dict,
                                before: Optional[float], after_getter) -> dict[str, Any]:
    """Capture one policy-accessible multi-view observation packet using official SPARK perception."""
    from spark_bench.libero_pro.conditions import phrases_for

    prompts = list(getattr(ex, 'prompts_for_refresh', None) or [])
    rename_map = dict(getattr(ex.cfg, '_mp_phrase_to_concept', None) or {})
    obj_phrases = phrases_for(ex, obj) if obj else set()
    cont_phrases = phrases_for(ex, container) if container else set()
    w, h = int(ex.cfg.cam_width), int(ex.cfg.cam_height)

    step_start = sim_step(getattr(ex, 'env', None))
    fresh_ag = fresh_wr = None
    for cam, fn in (('agentview', redetect_agentview), ('wrist', redetect_wrist)):
        try:
            res = fn(ex.env, ex.sam3, prompts, ex.cfg, all_instances=True)
        except Exception as e:  # noqa: BLE001
            ex.trial_meta.setdefault('pc_errors', []).append(f'{cam}:{e!r}'[:120])
            res = None
        if cam == 'agentview':
            fresh_ag = res
        else:
            fresh_wr = res

    step_end = sim_step(getattr(ex, 'env', None))
    after = after_getter(ex)
    npz_data: dict[str, np.ndarray] = {}

    ag_dets = []
    ag_rgb = wr_rgb = None
    if fresh_ag is not None:
        ag_rgb = fresh_ag.rgb
        if fresh_ag.depth is not None:
            npz_data['ag_depth'] = np.asarray(fresh_ag.depth, dtype=np.float32)
        if fresh_ag.cam is not None:
            npz_data['ag_cam_pos'] = np.asarray(fresh_ag.cam.pos, dtype=np.float64)
            npz_data['ag_cam_mat'] = np.asarray(fresh_ag.cam.mat, dtype=np.float64)
            npz_data['ag_cam_fovy'] = np.asarray([float(fresh_ag.cam.fovy)], dtype=np.float64)
            npz_data['ag_cam_K'] = _cam_intrinsics_K(fresh_ag.cam.fovy, w, h)
        ag_dets = _serialize_det_list(
            fresh_ag.dets, fresh_ag.depth, fresh_ag.cam, w, h,
            'ag', obj_phrases, cont_phrases, rename_map, npz_data,
        )

    wr_dets = []
    if fresh_wr is not None:
        wr_rgb = fresh_wr.rgb
        wr_dets = _serialize_det_list(
            fresh_wr.dets, fresh_wr.depth, fresh_wr.cam, w, h,
            'wr', obj_phrases, cont_phrases, rename_map, npz_data,
        )

    init_det_map = {}
    for idx_k, (k, d) in enumerate(sorted((getattr(ex, 'det_map', None) or {}).items())):
        concept = rename_map.get(k, k)
        if concept in obj_phrases or k in obj_phrases:
            role = 'obj'
        elif concept in cont_phrases or k in cont_phrases:
            role = 'container'
        else:
            role = 'other'
        pts = mask_points_3d(ex, d)
        pk = f'init_det_{idx_k}_pts3d'
        npz_data[pk] = np.asarray(pts, dtype=np.float32) if pts is not None else np.zeros((0, 3), dtype=np.float32)
        pos3d = getattr(d, 'position_3d', None)
        init_det_map[str(k)] = {
            'role': role,
            'concept_label': str(concept),
            'confidence': float(getattr(d, 'confidence', 0.0)),
            'position_3d': [float(x) for x in pos3d] if pos3d is not None else None,
            'n_pts3d': int(len(pts)) if pts is not None else 0,
            'npz_pts_key': pk,
        }

    pre_snap = getattr(ex, '_pre_place_snapshot', None)
    pre_place_det_map = []
    if pre_snap is not None:
        for i, ent in enumerate(pre_snap.get('entries', [])):
            concept = ent['concept_label']
            lbl = ent['label']
            if concept in obj_phrases or lbl in obj_phrases:
                role = 'obj'
            elif concept in cont_phrases or lbl in cont_phrases:
                role = 'container'
            else:
                role = 'other'
            pk = f'pre_det_{i}_pts3d'
            npz_data[pk] = ent['pts3d']
            pre_place_det_map.append({
                'idx': i,
                'label': lbl,
                'concept_label': concept,
                'role': role,
                'confidence': ent['confidence'],
                'position_3d': ent['position_3d'],
                'n_pts3d': ent['n_pts3d'],
                'npz_pts_key': pk,
            })

    try:
        ee_pos = [float(x) for x in ex._ee()]
    except Exception:
        ee_pos = None

    obs_meta = {
        'instruction': str(getattr(ex, 'instruction', '')),
        'obj_param': str(obj),
        'container_param': str(container),
        'relation_param': params.get('relation'),
        'container_phrases': sorted(cont_phrases),
        'aperture_before_m': float(before) if before is not None else None,
        'aperture_after_m': float(after) if after is not None else None,
        'ee_pos_m': ee_pos,
        'cam_w': w,
        'cam_h': h,
        'step_start': int(step_start),
        'step_end': int(step_end),
        'ag_dets': ag_dets,
        'wr_dets': wr_dets,
        'init_det_map': init_det_map,
        'pre_place_det_map': pre_place_det_map,
    }
    return {'obs_meta': obs_meta, 'npz_data': npz_data, 'ag_rgb': ag_rgb, 'wr_rgb': wr_rgb}


def _extract_json(text: str) -> dict:
    m = re.search(r'\{.*\}', (text or '').strip(), flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _run_vlm_verification(ex, pkt: dict[str, Any]) -> tuple[str, str, float]:
    """Query existing local VLM planner endpoint on current RGB observations."""
    ag_rgb, wr_rgb = pkt.get('ag_rgb'), pkt.get('wr_rgb')
    if ag_rgb is None and wr_rgb is None:
        return 'UNKNOWN', 'no_rgb_for_vlm', 0.0

    obs = pkt['obs_meta']
    rel = parse_relation(obs.get('relation_param'), obs.get('instruction', ''))
    rel_str = rel or 'ON or IN (from instruction)'
    ap_b = obs.get('aperture_before_m')
    ap_a = obs.get('aperture_after_m')
    ap_b_s = f'{ap_b:.4f} m' if ap_b is not None else 'unknown'
    ap_a_s = f'{ap_a:.4f} m' if ap_a is not None else 'unknown'

    imgs = []
    img_desc = []
    if ag_rgb is not None:
        imgs.append(Image.fromarray(ag_rgb))
        img_desc.append(f'{len(imgs)}) Agentview third-person RGB camera right after release.')
    if wr_rgb is not None:
        imgs.append(Image.fromarray(wr_rgb))
        img_desc.append(f'{len(imgs)}) Eye-in-hand wrist RGB camera right after release.')

    prompt = (
        'You are verifying a robot placement post-condition from visual and proprioceptive observations.\n'
        f'Task instruction: "{obs["instruction"]}"\n'
        f'Target object: "{obs.get("obj_param", "")}" | Target receptacle/surface: "{obs.get("container_param", "")}"\n'
        f'Requested placement relation: {rel_str}\n'
        f'Gripper aperture before release: {ap_b_s}; after release: {ap_a_s} '
        '(Franka open gripper ~0.079 m; closed ~0.001-0.045 m).\n\n'
        'Images provided in order:\n' + '\n'.join(img_desc) + '\n\n'
        'Judge carefully whether the placement relation is physically satisfied right now:\n'
        '- VERIFIED: clear visual + gripper evidence that the object is released and rests ON the support surface (for ON) or INSIDE the container cavity below its rim (for IN).\n'
        '- VIOLATED: clear evidence of failure (still held / jaws did not open, resting outside, floating/falling beside target, or wrong spatial relation).\n'
        '- UNKNOWN: occlusion, blur, or missing visual evidence makes a reliable verdict impossible.\n\n'
        'Return strict JSON: {"verdict": "VERIFIED"|"VIOLATED"|"UNKNOWN", "reason": "brief explanation"}'
    )

    client = getattr(ex, '_verify_vlm_client', None) or _get_vlm_client()
    t0 = time.perf_counter()
    try:
        raw = client.generate([prompt, *imgs], tag='verify_placed_vlm', temperature=0.0, json_only=True)
        dt = time.perf_counter() - t0
        parsed = _extract_json(raw)
        v = str(parsed.get('verdict', 'UNKNOWN')).strip().upper()
        if v not in ('VERIFIED', 'VIOLATED', 'UNKNOWN'):
            v = 'UNKNOWN'
        reason = str(parsed.get('reason', 'vlm_response'))[:160]
    except Exception as e:  # noqa: BLE001
        dt = time.perf_counter() - t0
        ex.trial_meta.setdefault('pc_errors', []).append(f'vlm:{e!r}'[:120])
        return 'UNKNOWN', 'vlm_error', dt

    ex.trial_meta['verify_vlm_calls'] = ex.trial_meta.get('verify_vlm_calls', 0) + 1
    return v, reason, dt


def verify_placed_dispatch(ex, params: dict, orig_fn) -> bool:
    """Dispatch verify_placed cleanly according to cfg.verify_placed_mode."""
    mode = getattr(ex.cfg, 'verify_placed_mode', 'original')
    if mode == 'original':
        return orig_fn(ex, params)

    from spark_bench.libero_pro.conditions import _record_check, aperture

    obj = params.get('obj') or params.get('keypoint_label') or getattr(ex, 'last_pick_label', '') or ''
    container = params.get('container') or params.get('target_label') or ''
    before = getattr(ex, '_aperture_at_release', None)
    after_now = aperture(ex)
    base_kw: dict[str, Any] = {
        'mode': mode,
        'obj': obj,
        'container': container,
        'aperture_before_m': before,
        'aperture_after_m': after_now,
        'step_entry': sim_step(getattr(ex, 'env', None)),
    }

    if not obj or not container or getattr(ex, 'sam3', None) is None or not getattr(ex, 'prompts_for_refresh', None):
        return _record_check(ex, 'verify_placed', 'abstain', 'no labels or no perception',
                             unresolved_uncertainty=True, **base_kw)

    vcfg = VerifierConfig()
    unknown_policy = getattr(ex.cfg, 'verify_unknown_policy', 'pass_abstain')
    unknown_ret_status = 'abstain' if unknown_policy == 'pass_abstain' else 'fail'

    # --- Mode B1: single-shot direct VLM ---
    if mode == 'vlm':
        pkt = _capture_observation_packet(ex, obj, container, params, before, aperture)
        v, reason, dt = _run_vlm_verification(ex, pkt)
        st = 'pass' if v == 'VERIFIED' else ('fail' if v == 'VIOLATED' else unknown_ret_status)
        return _record_check(
            ex, 'verify_placed', st, f'vlm:{reason}',
            verdict=v, vlm_used=True, vlm_dt_s=round(dt, 4), n_obs=1,
            unresolved_uncertainty=(v == 'UNKNOWN'),
            obs_trace=[{'obs': 1, 'step': pkt['obs_meta']['step_end'], 'verdict': v, 'reason': reason}],
            **base_kw,
        )

    # --- Mode B2: single-shot temporal geometric verifier without adaptive verification ---
    if mode == 'geom_temporal':
        pkt = _capture_observation_packet(ex, obj, container, params, before, aperture)
        res = verify_observation(pkt['obs_meta'], pkt['npz_data'], cfg=vcfg, use_temporal_prior=True)
        st = 'pass' if res.verdict == 'VERIFIED' else ('fail' if res.verdict == 'VIOLATED' else unknown_ret_status)
        return _record_check(
            ex, 'verify_placed', st, res.reason,
            verdict=res.verdict, vlm_used=False, n_obs=1,
            unresolved_uncertainty=(res.verdict == 'UNKNOWN'),
            temporal_status=res.metrics.get('temporal_status'),
            obs_trace=[{'obs': 1, 'step': pkt['obs_meta']['step_end'], 'verdict': res.verdict, 'reason': res.reason}],
            **base_kw,
        )

    # --- Mode Ours ('adaptive'): bounded settling + temporal geom + 2nd obs confirmation + VLM fallback ---
    settle_steps = int(getattr(ex.cfg, 'verify_settle_steps', 12))
    reobs_steps = int(getattr(ex.cfg, 'verify_reobs_steps', 10))
    steps_used = _step_settle(ex, settle_steps)

    pkt1 = _capture_observation_packet(ex, obj, container, params, before, aperture)
    res1 = verify_observation(pkt1['obs_meta'], pkt1['npz_data'], cfg=vcfg, use_temporal_prior=True)
    trace = [{
        'obs': 1,
        'step': pkt1['obs_meta']['step_end'],
        'verdict': res1.verdict,
        'reason': res1.reason,
        'temporal_status': res1.metrics.get('temporal_status'),
    }]

    if res1.verdict == 'VERIFIED':
        return _record_check(
            ex, 'verify_placed', 'pass', res1.reason,
            verdict='VERIFIED', n_obs=1, vlm_used=False, settle_steps=steps_used,
            temporal_status=res1.metrics.get('temporal_status'), obs_trace=trace, **base_kw,
        )

    # Bounded 2nd observation for BOTH VIOLATED (confirm before recovery!) and UNKNOWN (re-observe!)
    steps_used += _step_settle(ex, reobs_steps)
    pkt2 = _capture_observation_packet(ex, obj, container, params, before, aperture)
    res2 = verify_observation(pkt2['obs_meta'], pkt2['npz_data'], cfg=vcfg, use_temporal_prior=True)
    trace.append({
        'obs': 2,
        'step': pkt2['obs_meta']['step_end'],
        'verdict': res2.verdict,
        'reason': res2.reason,
        'temporal_status': res2.metrics.get('temporal_status'),
    })

    if res2.verdict == 'VERIFIED':
        resolved_unk = (res1.verdict == 'UNKNOWN')
        resolved_settle = (res1.verdict == 'VIOLATED')
        return _record_check(
            ex, 'verify_placed', 'pass', f'reobs_verified:{res2.reason}',
            verdict='VERIFIED', n_obs=2, vlm_used=False, settle_steps=steps_used,
            resolved_unknown=resolved_unk, settled_resolved=resolved_settle,
            temporal_status=res2.metrics.get('temporal_status'), obs_trace=trace, **base_kw,
        )

    # Two independent geometric VIOLATED verdicts -> confirmed failure, trigger official recovery
    if res1.verdict == 'VIOLATED' and res2.verdict == 'VIOLATED':
        return _record_check(
            ex, 'verify_placed', 'fail', f'confirmed_violated:{res2.reason}',
            verdict='VIOLATED', confirmed=True, n_obs=2, vlm_used=False, settle_steps=steps_used,
            temporal_status=res2.metrics.get('temporal_status'), obs_trace=trace, **base_kw,
        )

    # Either (UNKNOWN, UNKNOWN), (UNKNOWN, VIOLATED), or (VIOLATED, UNKNOWN): never trigger recovery
    # from a single unconfirmed violation or missing detection -> bounded local VLM fallback once
    v_vlm, v_reason, dt = _run_vlm_verification(ex, pkt2)
    trace.append({
        'obs': 'vlm_fallback',
        'step': pkt2['obs_meta']['step_end'],
        'verdict': v_vlm,
        'reason': v_reason,
        'dt_s': round(dt, 4),
    })

    if v_vlm == 'VERIFIED':
        return _record_check(
            ex, 'verify_placed', 'pass', f'vlm_resolved:{v_reason}',
            verdict='VERIFIED', n_obs=2, vlm_used=True, vlm_dt_s=round(dt, 4),
            settle_steps=steps_used, resolved_unknown=(res1.verdict == 'UNKNOWN'),
            obs_trace=trace, **base_kw,
        )
    if v_vlm == 'VIOLATED':
        return _record_check(
            ex, 'verify_placed', 'fail', f'vlm_confirmed_violated:{v_reason}',
            verdict='VIOLATED', n_obs=2, vlm_used=True, vlm_dt_s=round(dt, 4),
            settle_steps=steps_used, resolved_unknown=(res1.verdict == 'UNKNOWN' and res2.verdict == 'UNKNOWN'),
            obs_trace=trace, **base_kw,
        )

    # Persistent unresolved uncertainty -> record uncertainty & terminate via documented bounded policy
    return _record_check(
        ex, 'verify_placed', unknown_ret_status, f'persistent_unknown:{res2.reason}',
        verdict='UNKNOWN', n_obs=2, vlm_used=True, vlm_dt_s=round(dt, 4),
        settle_steps=steps_used, unresolved_uncertainty=True,
        unknown_policy=unknown_policy, obs_trace=trace, **base_kw,
    )
