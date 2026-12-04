"""Standalone task-conditioned 3D geometric placement verifier (ON / IN).

Operates strictly on policy-accessible observations:
  - Segmented object and target 3D point clouds (or RGB-D + masks + camera params)
  - Relation parameter (if provided) or perturbed task instruction
  - Gripper aperture state (before / after release)

Never accesses simulator truth, hidden body poses, or benchmark task names.
Never hardcodes object names or per-task thresholds.
Returns one of: 'VERIFIED', 'VIOLATED', 'UNKNOWN'.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional, Literal

import numpy as np
from scipy.spatial import ConvexHull, QhullError

Verdict = Literal['VERIFIED', 'VIOLATED', 'UNKNOWN']

HELD_MIN_M = 0.0018
OPEN_MIN_M = 0.06
OPEN_RISE_M = 0.002

_ON_PATTERNS = (
    r'\bon\s+top\s+of\b',
    r'\bonto\b',
    r'\bon\s+the\b',
    r'\bon\s+a\b',
    r'\bon\s+an\b',
    r'\bon\b',
)
_IN_PATTERNS = (
    r'\binside\b',
    r'\binto\b',
    r'\bwithin\b',
    r'\bin\s+the\b',
    r'\bin\s+a\b',
    r'\bin\s+an\b',
    r'\bin\b',
)
_PLACE_CLAUSE_RE = re.compile(
    r'\b(?:put|place|set|drop|insert|lay|position|stack|move)\b(.*)$',
    re.IGNORECASE,
)


@dataclass
class VerifierConfig:
    # Point sufficiency / validity
    min_obj_points: int = 15
    min_target_points: int = 15
    min_depth_m: float = 0.01
    max_depth_m: float = 10.0
    min_spatial_extent_m: float = 1e-4

    # Robust trimming against mask edge bleed
    outlier_mad_scale: float = 4.0

    # Gripper state checks
    use_gripper_open_check: bool = True
    use_gripper_held_check: bool = False  # if True, empty-before rejects unless visually overridden

    # ON thresholds (meters / fractions)
    on_hull_margin_m: float = 0.015
    on_local_band_m: float = 0.06
    on_min_support_frac: float = 0.45
    on_max_above_surface_m: float = 0.045
    on_max_below_surface_m: float = 0.050
    on_surface_top_percentile: float = 85.0
    on_obj_bottom_percentile: float = 5.0

    # IN thresholds (meters / fractions)
    in_hull_margin_m: float = 0.005
    in_rim_top_percentile: float = 95.0
    in_floor_bottom_percentile: float = 5.0
    in_min_container_height_m: float = 0.012
    in_min_z_penetration_m: float = 0.008
    in_floor_tol_m: float = 0.025
    in_rim_tol_m: float = 0.008
    in_lower_obj_fraction: float = 0.30
    in_min_xy_hull_frac: float = 0.50
    in_min_low_cavity_occ: float = 0.45


@dataclass
class VerifierResult:
    verdict: Verdict
    relation: Optional[str]
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


def parse_relation(relation_param: Optional[str] = None, instruction: str = '') -> Optional[str]:
    """Resolve placement relation ('ON' or 'IN') from explicit param or task instruction."""
    if relation_param is not None and str(relation_param).strip():
        r = str(relation_param).strip().lower()
        if r in ('on', 'ontop', 'on_top', 'on top', 'onto', 'above_surface'):
            return 'ON'
        if r in ('in', 'inside', 'into', 'within', 'contained'):
            return 'IN'

    text = (instruction or '').strip().lower()
    if not text:
        return None

    # Focus on the final placement clause (e.g. "Open the drawer and put the X inside")
    clause = text
    # Find the LAST occurrence of a placement verb so preambles like "open drawer on table" don't shadow
    matches = list(re.finditer(
        r'\b(?:put|place|set|drop|insert|lay|position|stack|move)\b',
        text,
    ))
    if matches:
        clause = text[matches[-1].start():]

    # Compare earliest/strongest explicit relation match inside placement clause
    on_pos = []
    for pat in _ON_PATTERNS:
        m = re.search(pat, clause)
        if m:
            on_pos.append((m.start(), pat))
    in_pos = []
    for pat in _IN_PATTERNS:
        m = re.search(pat, clause)
        if m:
            in_pos.append((m.start(), pat))

    if on_pos and not in_pos:
        return 'ON'
    if in_pos and not on_pos:
        return 'IN'
    if on_pos and in_pos:
        best_on = min(p[0] for p in on_pos)
        best_in = min(p[0] for p in in_pos)
        return 'IN' if best_in < best_on else 'ON'
    return None


def backproject_mask_points(
    mask: np.ndarray,
    depth: np.ndarray,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    *,
    fovy_deg: Optional[float] = None,
    K: Optional[np.ndarray] = None,
    min_depth_m: float = 0.01,
    max_depth_m: float = 10.0,
) -> np.ndarray:
    """Backproject valid mask pixels using metric depth and camera parameters (OpenGL frame)."""
    if mask is None or depth is None or cam_pos is None or cam_mat is None:
        return np.empty((0, 3), dtype=np.float64)
    mask_arr = np.asarray(mask)
    depth_arr = np.asarray(depth, dtype=np.float64)
    if mask_arr.shape[:2] != depth_arr.shape[:2] or mask_arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    h, w = depth_arr.shape[:2]
    ys, xs = np.where(mask_arr > 0)
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float64)
    dvals = depth_arr[ys, xs]
    valid = np.isfinite(dvals) & (dvals > min_depth_m) & (dvals < max_depth_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    vx = xs[valid].astype(np.float64)
    vy = ys[valid].astype(np.float64)
    vd = dvals[valid]
    if K is not None:
        K = np.asarray(K, dtype=np.float64)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
    elif fovy_deg is not None and fovy_deg > 0:
        f = float(h) / (2.0 * np.tan(np.deg2rad(float(fovy_deg)) / 2.0))
        fx = fy = f
        cx, cy = float(w) / 2.0, float(h) / 2.0
    else:
        return np.empty((0, 3), dtype=np.float64)
    pts_cam = np.stack([
        (vx - cx) * vd / fx,
        -(vy - cy) * vd / fy,
        -vd,
    ], axis=1)
    pts_world = (np.asarray(cam_mat, dtype=np.float64) @ pts_cam.T).T + np.asarray(cam_pos, dtype=np.float64)
    return pts_world[np.all(np.isfinite(pts_world), axis=1)]


def clean_point_cloud(
    pts: Optional[np.ndarray],
    *,
    min_points: int = 15,
    mad_scale: float = 4.0,
    min_extent_m: float = 1e-4,
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """Filter non-finite points and statistical boundary outliers; check point sufficiency."""
    if pts is None:
        return None, 'missing_points'
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        return None, 'empty_points'
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if len(arr) < min_points:
        return None, 'insufficient_finite_points'

    # Isotropic 3D radial MAD outlier rejection (avoids clipping asymmetric multi-face structures)
    if len(arr) >= 25:
        med = np.median(arr, axis=0)
        radii = np.linalg.norm(arr - med, axis=1)
        med_r = float(np.median(radii))
        mad_r = 1.4826 * float(np.median(np.abs(radii - med_r)))
        if mad_r > 1e-4:
            keep = radii <= (med_r + mad_scale * mad_r)
            if np.sum(keep) >= min_points:
                arr = arr[keep]

    extent = np.ptp(arr, axis=0)
    if float(np.max(extent)) < min_extent_m:
        return None, 'degenerate_zero_extent'
    return arr, None


def _points_in_hull_2d(
    query_xy: np.ndarray,
    ref_xy: np.ndarray,
    margin_m: float = 0.0,
) -> np.ndarray:
    """Boolean mask of whether each 2D query point lies within the (padded) 2D convex hull of ref_xy."""
    q = np.asarray(query_xy, dtype=np.float64)
    r = np.asarray(ref_xy, dtype=np.float64)
    if len(q) == 0:
        return np.zeros((0,), dtype=bool)
    if len(r) < 3:
        lo, hi = np.min(r, axis=0) - margin_m, np.max(r, axis=0) + margin_m
        return np.all((q >= lo) & (q <= hi), axis=1)
    try:
        hull = ConvexHull(r)
        # Hull equation for facet: dot(normal, x) + offset <= 0 (with unit outward normal)
        eq = hull.equations  # (F, 3): [nx, ny, d]
        normals = eq[:, :2]
        offsets = eq[:, 2]
        dists = q @ normals.T + offsets[None, :]
        return np.all(dists <= margin_m, axis=1)
    except (QhullError, ValueError):
        # Collinear fallback: PCA-oriented 2D bounding box
        c = np.mean(r, axis=0)
        centered = r - c
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        r_proj = centered @ vt.T
        q_proj = (q - c) @ vt.T
        lo, hi = np.min(r_proj, axis=0) - margin_m, np.max(r_proj, axis=0) + margin_m
        return np.all((q_proj >= lo) & (q_proj <= hi), axis=1)


def _min_xy_distance(query_xy: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
    """Nearest-neighbor 2D Euclidean distance from each query point to ref_xy."""
    if len(query_xy) == 0 or len(ref_xy) == 0:
        return np.full((len(query_xy),), np.inf)
    # Subsample reference cleanly if massive to keep latency < 5 ms
    r = ref_xy
    if len(r) > 2000:
        idx = np.linspace(0, len(r) - 1, 2000, dtype=int)
        r = r[idx]
    diff = query_xy[:, None, :] - r[None, :, :]
    return np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))


def _verify_on(
    obj: np.ndarray,
    target: np.ndarray,
    cfg: VerifierConfig,
) -> tuple[Verdict, str, dict[str, Any]]:
    # 1. Horizontal support overlap (hull + proximity)
    in_hull = _points_in_hull_2d(obj[:, :2], target[:, :2], margin_m=cfg.on_hull_margin_m)
    support_frac = float(np.mean(in_hull))
    min_xy_dists = _min_xy_distance(obj[:, :2], target[:, :2])
    near_target_frac = float(np.mean(min_xy_dists <= cfg.on_local_band_m))

    # Focus Z support check on local target region around the object footprint when well-populated
    obj_lo_xy = np.min(obj[:, :2], axis=0) - cfg.on_local_band_m
    obj_hi_xy = np.max(obj[:, :2], axis=0) + cfg.on_local_band_m
    local_mask = np.all((target[:, :2] >= obj_lo_xy) & (target[:, :2] <= obj_hi_xy), axis=1)
    t_ref = target[local_mask] if int(np.sum(local_mask)) >= cfg.min_target_points else target

    # Upper support plane of the target (handles multi-height structures like cabinets/racks)
    q_thresh = np.percentile(t_ref[:, 2], cfg.on_surface_top_percentile)
    upper_pts = t_ref[t_ref[:, 2] >= q_thresh - 1e-6]
    z_surf = float(np.median(upper_pts[:, 2]))

    z_obj_bot = float(np.percentile(obj[:, 2], cfg.on_obj_bottom_percentile))
    z_obj_top = float(np.percentile(obj[:, 2], 95.0))
    dz_bot = z_obj_bot - z_surf

    metrics = {
        'support_frac_hull': round(support_frac, 4),
        'near_target_frac': round(near_target_frac, 4),
        'z_surf_m': round(z_surf, 4),
        'z_obj_bot_m': round(z_obj_bot, 4),
        'z_obj_top_m': round(z_obj_top, 4),
        'dz_bot_m': round(dz_bot, 4),
        'n_obj': int(len(obj)),
        'n_target': int(len(target)),
        'n_target_local': int(len(t_ref)),
    }

    if support_frac < cfg.on_min_support_frac:
        return 'VIOLATED', 'insufficient_horizontal_support', metrics
    if dz_bot > cfg.on_max_above_surface_m:
        return 'VIOLATED', 'object_floating_above_surface', metrics
    if dz_bot < -cfg.on_max_below_surface_m or z_obj_top < z_surf - 0.01:
        return 'VIOLATED', 'object_below_support_surface', metrics
    return 'VERIFIED', 'supported_on_surface', metrics


def _verify_in(
    obj: np.ndarray,
    target: np.ndarray,
    cfg: VerifierConfig,
) -> tuple[Verdict, str, dict[str, Any]]:
    # 1. Estimate container vertical cavity geometry (floor & rim)
    z_floor = float(np.percentile(target[:, 2], cfg.in_floor_bottom_percentile))
    z_rim = float(np.percentile(target[:, 2], cfg.in_rim_top_percentile))
    cont_h = z_rim - z_floor

    # Rim XY boundary (upper band of container) and full container XY boundary
    rim_pts = target[target[:, 2] >= z_rim - max(0.02, 0.30 * cont_h)]
    xy_ref = rim_pts[:, :2] if len(rim_pts) >= cfg.min_target_points else target[:, :2]

    in_xy_hull = _points_in_hull_2d(obj[:, :2], xy_ref, margin_m=cfg.in_hull_margin_m)
    xy_hull_frac = float(np.mean(in_xy_hull))

    # Lower portion of the object (so tall objects standing in shallow containers still count!)
    low_cutoff = float(np.percentile(obj[:, 2], 100.0 * cfg.in_lower_obj_fraction))
    low_mask = obj[:, 2] <= low_cutoff + 1e-6
    low_pts = obj[low_mask]
    low_in_xy_hull = in_xy_hull[low_mask]

    # Object 3D occupancy inside the container cavity Z-interval [z_floor - tol, z_rim + tol]
    in_z_cavity = (obj[:, 2] >= z_floor - cfg.in_floor_tol_m) & (obj[:, 2] <= z_rim + cfg.in_rim_tol_m)
    occ_3d_frac = float(np.mean(in_xy_hull & in_z_cavity))

    low_in_z = (low_pts[:, 2] >= z_floor - cfg.in_floor_tol_m) & (low_pts[:, 2] <= z_rim + cfg.in_rim_tol_m)
    low_occ_3d_frac = float(np.mean(low_in_xy_hull & low_in_z)) if len(low_pts) > 0 else 0.0
    low_xy_frac = float(np.mean(low_in_xy_hull)) if len(low_pts) > 0 else 0.0

    z_obj_bot = float(np.percentile(obj[:, 2], 5.0))
    z_obj_top = float(np.percentile(obj[:, 2], 95.0))
    z_penetration = z_rim - z_obj_bot

    metrics = {
        'z_floor_m': round(z_floor, 4),
        'z_rim_m': round(z_rim, 4),
        'container_height_m': round(cont_h, 4),
        'z_obj_bot_m': round(z_obj_bot, 4),
        'z_obj_top_m': round(z_obj_top, 4),
        'z_penetration_m': round(z_penetration, 4),
        'xy_hull_frac': round(xy_hull_frac, 4),
        'low_xy_hull_frac': round(low_xy_frac, 4),
        'occ_3d_frac': round(occ_3d_frac, 4),
        'low_occ_3d_frac': round(low_occ_3d_frac, 4),
        'n_obj': int(len(obj)),
        'n_target': int(len(target)),
    }

    if cont_h < cfg.in_min_container_height_m:
        return 'UNKNOWN', 'insufficient_container_depth_geometry', metrics
    if low_xy_frac < cfg.in_min_xy_hull_frac or xy_hull_frac < 0.35:
        return 'VIOLATED', 'object_outside_container_xy_region', metrics
    if z_penetration < cfg.in_min_z_penetration_m:
        return 'VIOLATED', 'object_above_container_rim', metrics
    if z_obj_top < z_floor - cfg.in_floor_tol_m:
        return 'VIOLATED', 'object_below_container_floor', metrics
    if low_occ_3d_frac < cfg.in_min_low_cavity_occ:
        return 'VIOLATED', 'insufficient_cavity_occupancy', metrics
    return 'VERIFIED', 'contained_inside_region', metrics


def verify_placement_geometry(
    obj_pts: Optional[np.ndarray],
    target_pts: Optional[np.ndarray],
    relation: Optional[str] = None,
    *,
    instruction: str = '',
    aperture_before_m: Optional[float] = None,
    aperture_after_m: Optional[float] = None,
    cfg: Optional[VerifierConfig] = None,
) -> VerifierResult:
    """Core standalone 3D geometric placement verifier."""
    cfg = cfg or VerifierConfig()
    rel = parse_relation(relation, instruction)
    if rel is None:
        return VerifierResult('UNKNOWN', None, 'unresolved_relation', {})

    if cfg.use_gripper_open_check and aperture_before_m is not None and aperture_after_m is not None:
        if aperture_after_m < OPEN_MIN_M and (aperture_after_m - aperture_before_m) < OPEN_RISE_M:
            return VerifierResult('VIOLATED', rel, 'jaws_did_not_open', {
                'aperture_before_m': float(aperture_before_m),
                'aperture_after_m': float(aperture_after_m),
            })

    obj_clean, obj_err = clean_point_cloud(
        obj_pts, min_points=cfg.min_obj_points,
        mad_scale=cfg.outlier_mad_scale, min_extent_m=cfg.min_spatial_extent_m,
    )
    if obj_err is not None:
        return VerifierResult('UNKNOWN', rel, f'obj_{obj_err}', {
            'n_raw_obj': 0 if obj_pts is None else int(len(obj_pts)),
        })

    target_clean, tgt_err = clean_point_cloud(
        target_pts, min_points=cfg.min_target_points,
        mad_scale=cfg.outlier_mad_scale, min_extent_m=cfg.min_spatial_extent_m,
    )
    if tgt_err is not None:
        return VerifierResult('UNKNOWN', rel, f'target_{tgt_err}', {
            'n_raw_target': 0 if target_pts is None else int(len(target_pts)),
        })

    if cfg.use_gripper_held_check and aperture_before_m is not None and aperture_before_m < HELD_MIN_M:
        return VerifierResult('VIOLATED', rel, 'nothing_held_at_release', {
            'aperture_before_m': float(aperture_before_m),
        })

    if rel == 'ON':
        verdict, reason, metrics = _verify_on(obj_clean, target_clean, cfg)
    else:
        verdict, reason, metrics = _verify_in(obj_clean, target_clean, cfg)

    if aperture_before_m is not None:
        metrics['aperture_before_m'] = round(float(aperture_before_m), 5)
    if aperture_after_m is not None:
        metrics['aperture_after_m'] = round(float(aperture_after_m), 5)
    return VerifierResult(verdict, rel, reason, metrics)


def _select_best_detection(
    cands: list[dict],
    anchor_xyz: Optional[np.ndarray] = None,
    min_conf: float = 0.25,
) -> Optional[dict]:
    valid = [d for d in cands if d.get('confidence', 0.0) >= min_conf and d.get('position_3d') is not None and d.get('n_pts3d', 0) > 0]
    if not valid:
        return None
    if anchor_xyz is not None and len(valid) > 1:
        # Prefer confident candidates closest to anchor (e.g. release ee_pos), breaking ties by confidence
        def _score(d):
            dist = float(np.linalg.norm(np.asarray(d['position_3d'], dtype=np.float64) - anchor_xyz))
            return (-round(dist, 3), float(d['confidence']))
        # Only use anchor proximity if some candidate is reasonably close (<= 0.35m)
        dists = [float(np.linalg.norm(np.asarray(d['position_3d'], dtype=np.float64) - anchor_xyz)) for d in valid]
        if min(dists) <= 0.35:
            return max(valid, key=lambda d: (float(np.linalg.norm(np.asarray(d['position_3d'], dtype=np.float64) - anchor_xyz)) <= 0.35, float(d['confidence']) - 1.5 * float(np.linalg.norm(np.asarray(d['position_3d'], dtype=np.float64) - anchor_xyz))))
    return max(valid, key=lambda d: float(d['confidence']))


def extract_policy_point_clouds(
    obs: dict,
    npz_data: Any,
    *,
    min_conf: float = 0.25,
    weak_target_conf: float = 0.08,
    use_init_target_fallback: bool = True,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
    """Extract policy-accessible 3D object & target point clouds from logged multi-view observations."""
    ee_pos = np.asarray(obs['ee_pos_m'], dtype=np.float64) if obs.get('ee_pos_m') is not None else None

    ag_obj_cands = [d for d in obs.get('ag_dets', []) if d.get('role') == 'obj']
    wr_obj_cands = [d for d in obs.get('wr_dets', []) if d.get('role') == 'obj']

    best_ag_obj = _select_best_detection(ag_obj_cands, anchor_xyz=ee_pos, min_conf=min_conf)
    best_wr_obj = _select_best_detection(wr_obj_cands, anchor_xyz=ee_pos, min_conf=min_conf)

    obj_parts = []
    obj_sources = []
    anchor_obj = None
    if best_ag_obj is not None and best_wr_obj is not None:
        # Choose primary by confidence (or proximity to ee), fuse other view if consistent (<= 0.12m)
        primary, secondary, ptag, stag = (
            (best_ag_obj, best_wr_obj, 'ag', 'wr')
            if float(best_ag_obj['confidence']) >= float(best_wr_obj['confidence'])
            else (best_wr_obj, best_ag_obj, 'wr', 'ag')
        )
        p_pos = np.asarray(primary['position_3d'], dtype=np.float64)
        s_pos = np.asarray(secondary['position_3d'], dtype=np.float64)
        anchor_obj = p_pos
        obj_parts.append(np.asarray(npz_data[primary['npz_pts_key']], dtype=np.float64))
        obj_sources.append(f'{ptag}:{primary["label"]}({primary["confidence"]:.2f})')
        if float(np.linalg.norm(p_pos - s_pos)) <= 0.12:
            obj_parts.append(np.asarray(npz_data[secondary['npz_pts_key']], dtype=np.float64))
            obj_sources.append(f'{stag}:{secondary["label"]}({secondary["confidence"]:.2f})')
    elif best_ag_obj is not None:
        anchor_obj = np.asarray(best_ag_obj['position_3d'], dtype=np.float64)
        obj_parts.append(np.asarray(npz_data[best_ag_obj['npz_pts_key']], dtype=np.float64))
        obj_sources.append(f'ag:{best_ag_obj["label"]}({best_ag_obj["confidence"]:.2f})')
    elif best_wr_obj is not None:
        anchor_obj = np.asarray(best_wr_obj['position_3d'], dtype=np.float64)
        obj_parts.append(np.asarray(npz_data[best_wr_obj['npz_pts_key']], dtype=np.float64))
        obj_sources.append(f'wr:{best_wr_obj["label"]}({best_wr_obj["confidence"]:.2f})')

    obj_pts = np.concatenate(obj_parts, axis=0) if obj_parts else None

    # Target point cloud extraction
    ag_tgt_cands = [d for d in obs.get('ag_dets', []) if d.get('role') == 'container']
    wr_tgt_cands = [d for d in obs.get('wr_dets', []) if d.get('role') == 'container']
    best_ag_tgt = _select_best_detection(ag_tgt_cands, anchor_xyz=anchor_obj, min_conf=min_conf)
    best_wr_tgt = _select_best_detection(wr_tgt_cands, anchor_xyz=anchor_obj, min_conf=min_conf)

    init_tgts = [dict(label=k, **v) for k, v in (obs.get('init_det_map') or {}).items()
                 if v.get('role') == 'container' and v.get('position_3d') is not None and v.get('n_pts3d', 0) > 0]
    best_init_tgt = max(init_tgts, key=lambda d: float(d.get('confidence', 0.0))) if init_tgts else None

    tgt_parts = []
    tgt_sources = []
    if best_ag_tgt is not None:
        tgt_parts.append(np.asarray(npz_data[best_ag_tgt['npz_pts_key']], dtype=np.float64))
        tgt_sources.append(f'ag:{best_ag_tgt["label"]}({best_ag_tgt["confidence"]:.2f})')
        ag_tpos = np.asarray(best_ag_tgt['position_3d'], dtype=np.float64)
        if best_wr_tgt is not None and float(np.linalg.norm(ag_tpos - np.asarray(best_wr_tgt['position_3d'], dtype=np.float64))) <= 0.20:
            tgt_parts.append(np.asarray(npz_data[best_wr_tgt['npz_pts_key']], dtype=np.float64))
            tgt_sources.append(f'wr:{best_wr_tgt["label"]}({best_wr_tgt["confidence"]:.2f})')
    elif best_wr_tgt is not None:
        tgt_parts.append(np.asarray(npz_data[best_wr_tgt['npz_pts_key']], dtype=np.float64))
        tgt_sources.append(f'wr:{best_wr_tgt["label"]}({best_wr_tgt["confidence"]:.2f})')
    elif use_init_target_fallback:
        # Handle fresh target occlusion by the placed object / gripper: use aligned weak fresh target + initial bound mask
        weak_ag = _select_best_detection(ag_tgt_cands, anchor_xyz=anchor_obj, min_conf=weak_target_conf)
        if weak_ag is not None and best_init_tgt is not None:
            d_align = float(np.linalg.norm(
                np.asarray(weak_ag['position_3d'], dtype=np.float64)[:2]
                - np.asarray(best_init_tgt['position_3d'], dtype=np.float64)[:2]
            ))
            if d_align <= 0.15:
                tgt_parts.append(np.asarray(npz_data[weak_ag['npz_pts_key']], dtype=np.float64))
                tgt_parts.append(np.asarray(npz_data[best_init_tgt['npz_pts_key']], dtype=np.float64))
                tgt_sources.append(f'weak_ag+init:{weak_ag["label"]}({weak_ag["confidence"]:.2f})')
        elif best_init_tgt is not None and float(best_init_tgt.get('confidence', 0.0)) >= 0.15:
            tgt_parts.append(np.asarray(npz_data[best_init_tgt['npz_pts_key']], dtype=np.float64))
            tgt_sources.append(f'init:{best_init_tgt["label"]}({best_init_tgt["confidence"]:.2f})')

    target_pts = np.concatenate(tgt_parts, axis=0) if tgt_parts else None
    info = {'obj_sources': obj_sources, 'target_sources': tgt_sources}
    return obj_pts, target_pts, info


def verify_observation(
    obs: dict,
    npz_data: Any,
    *,
    cfg: Optional[VerifierConfig] = None,
    use_init_target_fallback: bool = True,
) -> VerifierResult:
    """Verify a policy-accessible observation packet returned by verify_placed logger."""
    obj_pts, target_pts, info = extract_policy_point_clouds(
        obs, npz_data, use_init_target_fallback=use_init_target_fallback,
    )
    res = verify_placement_geometry(
        obj_pts, target_pts,
        relation=obs.get('relation_param'),
        instruction=obs.get('instruction', ''),
        aperture_before_m=obs.get('aperture_before_m'),
        aperture_after_m=obs.get('aperture_after_m'),
        cfg=cfg,
    )
    res.metrics.update(info)
    return res
