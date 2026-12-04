"""Standalone task-conditioned temporal 3D geometric placement verifier (ON / IN).

Implements Sprint 11.1 improvements over V1:
  - CP1: Local physical support evidence under object-bottom footprint (no global convex hull acceptance),
         tighter floating tolerance (2.5 cm rejected), observable-gap vs occlusion UNKNOWN distinction.
  - CP2: Explicit pre-placement temporal target alignment & fusion (rejecting moved/stale or
         inconsistent priors as UNKNOWN, restoring occluded container rims and surfaces when aligned).
  - CP3: Exact O(N log M) nearest-neighbor queries via scipy.spatial.cKDTree.

Operates strictly on policy-accessible observations. Never accesses simulator truth,
hidden body poses, or benchmark task names, and never hardcodes object names.
Returns one of: 'VERIFIED', 'VIOLATED', 'UNKNOWN'.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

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


@dataclass
class VerifierConfig:
    # Point sufficiency / validity
    min_obj_points: int = 15
    min_target_points: int = 15
    min_depth_m: float = 0.01
    max_depth_m: float = 10.0
    min_spatial_extent_m: float = 1e-4

    # Robust isotropic 3D radial MAD outlier filtering
    outlier_mad_scale: float = 4.0

    # Gripper state checks
    use_gripper_open_check: bool = True
    use_gripper_held_check: bool = False

    # ON verification (CP1: local support geometry, no global hull acceptance)
    on_local_band_m: float = 0.08
    on_support_radius_m: float = 0.020
    on_min_direct_support_frac: float = 0.45
    on_disjoint_radius_m: float = 0.08
    on_max_above_surface_m: float = 0.015
    on_max_below_surface_m: float = 0.045
    on_surface_top_percentile: float = 75.0
    on_obj_bottom_percentile: float = 5.0
    on_surface_band_m: float = 0.030
    on_gap_drop_m: float = 0.025
    on_min_gap_obs_points: int = 10

    # IN verification (CP2: rim coverage + 3D cavity occupancy)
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
    in_min_rim_azimuth_deg: float = 200.0

    # Temporal prior alignment tolerances (CP2)
    temporal_inlier_dist_m: float = 0.030
    temporal_min_inlier_frac: float = 0.65
    temporal_max_median_dist_m: float = 0.025
    temporal_max_p75_dist_m: float = 0.035
    temporal_max_z_top_diff_m: float = 0.035
    temporal_min_prior_coverage: float = 0.40
    temporal_max_circle_center_shift_m: float = 0.025
    temporal_max_circle_rad_diff_m: float = 0.025
    temporal_min_circle_span_deg: float = 85.0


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

    clause = text
    matches = list(re.finditer(
        r'\b(?:put|place|set|drop|insert|lay|position|stack|move)\b',
        text,
    ))
    if matches:
        clause = text[matches[-1].start():]

    on_pos = [m.start() for pat in _ON_PATTERNS if (m := re.search(pat, clause))]
    in_pos = [m.start() for pat in _IN_PATTERNS if (m := re.search(pat, clause))]

    if on_pos and not in_pos:
        return 'ON'
    if in_pos and not on_pos:
        return 'IN'
    if on_pos and in_pos:
        return 'IN' if min(in_pos) < min(on_pos) else 'ON'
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
    """Filter non-finite points and isotropic 3D radial outliers; check point sufficiency."""
    if pts is None:
        return None, 'missing_points'
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        return None, 'empty_points'
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if len(arr) < min_points:
        return None, 'insufficient_finite_points'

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


def _min_xy_distance(query_xy: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
    """Exact 2D nearest-neighbor Euclidean distances via scipy.spatial.cKDTree."""
    q = np.asarray(query_xy, dtype=np.float64)
    r = np.asarray(ref_xy, dtype=np.float64)
    if len(q) == 0 or len(r) == 0:
        return np.full((len(q),), np.inf, dtype=np.float64)
    tree = cKDTree(r)
    dists, _ = tree.query(q, k=1)
    return np.asarray(dists, dtype=np.float64)


def _min_3d_distance(query_xyz: np.ndarray, ref_xyz: np.ndarray) -> np.ndarray:
    """Exact 3D nearest-neighbor Euclidean distances via scipy.spatial.cKDTree."""
    q = np.asarray(query_xyz, dtype=np.float64)
    r = np.asarray(ref_xyz, dtype=np.float64)
    if len(q) == 0 or len(r) == 0:
        return np.full((len(q),), np.inf, dtype=np.float64)
    tree = cKDTree(r)
    dists, _ = tree.query(q, k=1)
    return np.asarray(dists, dtype=np.float64)


def _min_xy_distance_bruteforce(query_xy: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
    """Reference brute-force 2D nearest-neighbor distance (used only for CP3 verification)."""
    q = np.asarray(query_xy, dtype=np.float64)
    r = np.asarray(ref_xy, dtype=np.float64)
    if len(q) == 0 or len(r) == 0:
        return np.full((len(q),), np.inf, dtype=np.float64)
    diff = q[:, None, :] - r[None, :, :]
    return np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))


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
        eq = hull.equations
        dists = q @ eq[:, :2].T + eq[:, 2][None, :]
        return np.all(dists <= margin_m, axis=1)
    except (QhullError, ValueError):
        c = np.mean(r, axis=0)
        centered = r - c
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        r_proj = centered @ vt.T
        q_proj = (q - c) @ vt.T
        lo, hi = np.min(r_proj, axis=0) - margin_m, np.max(r_proj, axis=0) + margin_m
        return np.all((q_proj >= lo) & (q_proj <= hi), axis=1)


def _az_span_around(pts_xy: np.ndarray, center_xy: np.ndarray) -> float:
    ang = np.sort(np.arctan2(pts_xy[:, 1] - center_xy[1], pts_xy[:, 0] - center_xy[0]))
    gaps = np.diff(ang)
    wrap_gap = (2.0 * np.pi) - (ang[-1] - ang[0])
    max_gap = float(max(np.max(gaps), wrap_gap))
    return float(np.rad2deg(max(0.0, 2.0 * np.pi - max_gap)))


def _fit_circle_2d(pts_xy: np.ndarray):
    """Algebraic Kasa 2D circle fit -> (center_xy, radius, rmse, az_span_deg) or None."""
    bbox_diag = float(np.linalg.norm(np.ptp(pts_xy, axis=0))) if len(pts_xy) else 0.0
    if len(pts_xy) < 10 or bbox_diag <= 1e-4:
        return None
    A = np.column_stack([2.0 * pts_xy[:, 0], 2.0 * pts_xy[:, 1], np.ones(len(pts_xy))])
    b = pts_xy[:, 0] ** 2 + pts_xy[:, 1] ** 2
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        if rank != 3:
            return None
        cx, cy, c0 = sol
        r2 = c0 + cx * cx + cy * cy
        if r2 <= 0:
            return None
        rad = float(np.sqrt(r2))
        center = np.array([cx, cy], dtype=np.float64)
        dists = np.linalg.norm(pts_xy - center, axis=1)
        rmse = float(np.sqrt(np.mean((dists - rad) ** 2)))
        if rad <= 1.5 * bbox_diag and rmse <= 0.035:
            return center, rad, rmse, _az_span_around(pts_xy, center)
    except Exception:
        return None
    return None


def _azimuth_coverage_deg(pts_xy: np.ndarray) -> float:
    """Angular span (degrees in [0, 360]) around container center (using circle fit for curved rims)."""
    if len(pts_xy) < 3:
        return 0.0
    c_mean = np.mean(pts_xy, axis=0)
    span_mean = _az_span_around(pts_xy, c_mean)
    fit = _fit_circle_2d(pts_xy)
    if fit is not None:
        return min(span_mean, fit[3])
    return span_mean


def _labels_compatible(curr_label: Optional[str], prior_label: Optional[str],
                       valid_target_phrases: Optional[set[str]] = None) -> bool:
    if not curr_label or not prior_label:
        return True
    cl = str(curr_label).strip().lower()
    pl = str(prior_label).strip().lower()
    if cl == pl or cl in pl or pl in cl:
        return True
    if valid_target_phrases:
        low_phrases = {p.lower() for p in valid_target_phrases}
        if cl in low_phrases and pl in low_phrases:
            return True
    cw = set(cl.split())
    pw = set(pl.split())
    if cw & pw:
        return True
    return False


def resolve_temporal_target(
    curr_pts: Optional[np.ndarray],
    prior_pts: Optional[np.ndarray],
    cfg: VerifierConfig,
    *,
    curr_label: Optional[str] = None,
    prior_label: Optional[str] = None,
    valid_target_phrases: Optional[set[str]] = None,
    pose_binding_consistent: bool = False,
) -> tuple[Optional[np.ndarray], str, Optional[str], dict[str, Any]]:
    """Validate pre-placement target prior separating identity, surface overlap, and pose consistency."""
    curr_clean, curr_err = clean_point_cloud(
        curr_pts, min_points=cfg.min_target_points,
        mad_scale=cfg.outlier_mad_scale, min_extent_m=cfg.min_spatial_extent_m,
    )
    prior_clean, prior_err = clean_point_cloud(
        prior_pts, min_points=cfg.min_target_points,
        mad_scale=cfg.outlier_mad_scale, min_extent_m=cfg.min_spatial_extent_m,
    )

    if curr_clean is None:
        reason = f'target_{curr_err}_cannot_validate_prior' if prior_clean is not None else f'target_{curr_err}'
        return None, 'missing_current', reason, {
            'temporal_status': 'missing_current',
            'target_identity_ok': False,
            'surface_overlap_ok': False,
            'pose_consistency_ok': False,
            'n_curr_raw': 0 if curr_pts is None else int(len(curr_pts)),
            'n_prior_clean': 0 if prior_clean is None else int(len(prior_clean)),
        }

    if prior_clean is None:
        return curr_clean, 'curr_only_no_prior', None, {
            'temporal_status': 'curr_only_no_prior',
            'target_identity_ok': True,
            'surface_overlap_ok': False,
            'pose_consistency_ok': False,
            'n_curr_clean': int(len(curr_clean)),
            'n_prior_raw': 0 if prior_pts is None else int(len(prior_pts)),
        }

    # 1. Target identity check
    target_identity_ok = _labels_compatible(curr_label, prior_label, valid_target_phrases)
    if not target_identity_ok:
        return None, 'inconsistent_prior_identity', 'inconsistent_prior_identity', {
            'temporal_status': 'inconsistent_prior_identity',
            'target_identity_ok': False,
            'surface_overlap_ok': False,
            'pose_consistency_ok': False,
            'curr_label': curr_label,
            'prior_label': prior_label,
        }

    # 2. Asymmetric surface overlap check (curr -> prior): necessary, NOT sufficient for pose consistency
    d_c2p = _min_3d_distance(curr_clean, prior_clean)
    med_d = float(np.median(d_c2p))
    p75_d = float(np.percentile(d_c2p, 75))
    inlier_frac = float(np.mean(d_c2p <= cfg.temporal_inlier_dist_m))
    z_top_diff = abs(float(np.percentile(curr_clean[:, 2], 95)) - float(np.percentile(prior_clean[:, 2], 95)))

    surface_overlap_ok = (
        med_d <= cfg.temporal_max_median_dist_m
        and p75_d <= cfg.temporal_max_p75_dist_m
        and inlier_frac >= cfg.temporal_min_inlier_frac
    )

    # 3. Independent pose consistency check (rejects small overlapping interior patches of translated planes)
    d_p2c = _min_3d_distance(prior_clean, curr_clean)
    prior_cov_frac = float(np.mean(d_p2c <= cfg.temporal_inlier_dist_m))
    pose_method = 'none'
    pose_consistency_ok = False

    if prior_cov_frac >= cfg.temporal_min_prior_coverage:
        pose_consistency_ok = True
        pose_method = 'symmetric_coverage'
    else:
        fit_c = _fit_circle_2d(curr_clean[:, :2])
        fit_p = _fit_circle_2d(prior_clean[:, :2])
        if fit_c is not None and fit_p is not None:
            c_c, r_c, _, az_c = fit_c
            c_p, r_p, _, _ = fit_p
            if (az_c >= cfg.temporal_min_circle_span_deg
                    and float(np.linalg.norm(c_c - c_p)) <= cfg.temporal_max_circle_center_shift_m
                    and abs(r_c - r_p) <= cfg.temporal_max_circle_rad_diff_m):
                pose_consistency_ok = True
                pose_method = 'curved_boundary_lock'
        if not pose_consistency_ok and pose_binding_consistent:
            pose_consistency_ok = True
            pose_method = 'policy_binding'

    metrics = {
        'temporal_status': 'pending',
        'target_identity_ok': target_identity_ok,
        'surface_overlap_ok': surface_overlap_ok,
        'pose_consistency_ok': pose_consistency_ok,
        'pose_consistency_method': pose_method,
        'prior_coverage_frac': round(prior_cov_frac, 4),
        'temporal_med_dist_m': round(med_d, 4),
        'temporal_p75_dist_m': round(p75_d, 4),
        'temporal_inlier_frac': round(inlier_frac, 4),
        'temporal_z_top_diff_m': round(z_top_diff, 4),
        'n_curr_clean': int(len(curr_clean)),
        'n_prior_clean': int(len(prior_clean)),
    }

    if not surface_overlap_ok:
        metrics['temporal_status'] = 'target_moved_or_inconsistent_prior'
        return None, 'target_moved_or_inconsistent_prior', 'target_moved_or_inconsistent_prior', metrics

    if not pose_consistency_ok:
        metrics['temporal_status'] = 'ambiguous_pose_partial_overlap'
        return None, 'ambiguous_pose_partial_overlap', 'ambiguous_pose_partial_overlap', metrics

    metrics['temporal_status'] = 'fused_aligned'
    curr_inliers = curr_clean[d_c2p <= cfg.temporal_inlier_dist_m]
    fused = np.concatenate([curr_inliers, prior_clean], axis=0) if len(curr_inliers) > 0 else prior_clean
    return fused, 'fused_aligned', None, metrics


def _check_observable_gap(
    unsupported_obj_xy: np.ndarray,
    surf_pts: np.ndarray,
    z_surf: float,
    background_pts: Optional[np.ndarray],
    cfg: VerifierConfig,
) -> tuple[bool, int]:
    """Check whether valid background depth/points beneath unsupported obj_bot prove an open gap."""
    if background_pts is None or len(background_pts) == 0 or len(unsupported_obj_xy) == 0:
        return False, 0
    bg = np.asarray(background_pts, dtype=np.float64)
    bg = bg[np.all(np.isfinite(bg), axis=1)]
    if len(bg) == 0:
        return False, 0
    # Background points clearly below the support surface inside the unsupported footprint / gap
    below = bg[bg[:, 2] < z_surf - cfg.on_gap_drop_m]
    if len(below) == 0:
        return False, 0
    # Must sit right beneath/adjacent to the unsupported object bottom (within 3 cm) and spanned by target
    d_to_unsupp = _min_xy_distance(below[:, :2], unsupported_obj_xy)
    in_gap_region = d_to_unsupp <= 0.030
    if len(surf_pts) >= 3:
        in_hull = _points_in_hull_2d(below[:, :2], surf_pts[:, :2], margin_m=0.01)
        in_gap_region &= in_hull
    n_gap = int(np.sum(in_gap_region))
    return n_gap >= cfg.on_min_gap_obs_points, n_gap


def _verify_on(
    obj: np.ndarray,
    target: np.ndarray,
    cfg: VerifierConfig,
    *,
    background_pts: Optional[np.ndarray] = None,
) -> tuple[Verdict, str, dict[str, Any]]:
    z_obj_bot = float(np.percentile(obj[:, 2], cfg.on_obj_bottom_percentile))
    z_obj_top = float(np.percentile(obj[:, 2], 95.0))
    bot_cutoff = min(z_obj_bot + 0.020, float(np.percentile(obj[:, 2], 25.0)))
    obj_bot = obj[obj[:, 2] <= bot_cutoff + 1e-6]

    # Fast check: is there any target point near obj_bot horizontally?
    d_any = _min_xy_distance(obj_bot[:, :2], target[:, :2])
    min_xy = float(np.min(d_any))
    near_any_frac = float(np.mean(d_any <= cfg.on_disjoint_radius_m))

    # Local target neighborhood around obj_bot
    d_tgt_to_bot = _min_xy_distance(target[:, :2], obj_bot[:, :2])
    t_local = target[d_tgt_to_bot <= cfg.on_local_band_m]

    metrics: dict[str, Any] = {
        'min_xy_dist_m': round(min_xy, 4),
        'near_any_frac': round(near_any_frac, 4),
        'z_obj_bot_m': round(z_obj_bot, 4),
        'z_obj_top_m': round(z_obj_top, 4),
        'n_obj': int(len(obj)),
        'n_obj_bot': int(len(obj_bot)),
        'n_target': int(len(target)),
        'n_target_local': int(len(t_local)),
    }

    if min_xy > cfg.on_disjoint_radius_m or near_any_frac < 0.05:
        return 'VIOLATED', 'no_target_support_near_object', metrics

    if len(t_local) < cfg.min_target_points:
        return 'UNKNOWN', 'supporting_surface_heavily_occluded', metrics

    # Top horizontal support surface of the local target region
    q_surf = float(np.percentile(t_local[:, 2], cfg.on_surface_top_percentile))
    upper_local = t_local[t_local[:, 2] >= q_surf - 1e-6]
    z_surf = float(np.median(upper_local[:, 2]))
    surf_pts = t_local[t_local[:, 2] >= z_surf - cfg.on_surface_band_m]

    d_surf = _min_xy_distance(obj_bot[:, :2], surf_pts[:, :2]) if len(surf_pts) >= 5 else d_any
    direct_mask = d_surf <= cfg.on_support_radius_m
    direct_supp_frac = float(np.mean(direct_mask))
    dz_bot = z_obj_bot - z_surf

    metrics.update({
        'z_surf_m': round(z_surf, 4),
        'dz_bot_m': round(dz_bot, 4),
        'direct_supp_frac': round(direct_supp_frac, 4),
        'med_bot_to_surf_xy_m': round(float(np.median(d_surf)), 4),
    })

    # Height violation checks (even partial/adjacent support cleanly catches floating/below)
    if dz_bot > cfg.on_max_above_surface_m:
        return 'VIOLATED', 'object_floating_above_surface', metrics
    if dz_bot < -cfg.on_max_below_surface_m or z_obj_top < z_surf - 0.010:
        return 'VIOLATED', 'object_below_support_surface', metrics

    # Local direct physical support beneath object bottom (NO empty-hull acceptance)
    if direct_supp_frac < cfg.on_min_direct_support_frac:
        unsupp_xy = obj_bot[~direct_mask, :2]
        gap_obs, n_gap = _check_observable_gap(unsupp_xy, surf_pts, z_surf, background_pts, cfg)
        metrics['gap_observable'] = gap_obs
        metrics['n_gap_obs_pts'] = n_gap
        if gap_obs:
            return 'VIOLATED', 'unsupported_over_observable_gap', metrics
        return 'UNKNOWN', 'supporting_surface_unobserved_or_occluded', metrics

    return 'VERIFIED', 'supported_on_surface', metrics


def _verify_in(
    obj: np.ndarray,
    target: np.ndarray,
    cfg: VerifierConfig,
) -> tuple[Verdict, str, dict[str, Any]]:
    z_floor = float(np.percentile(target[:, 2], cfg.in_floor_bottom_percentile))
    z_rim = float(np.percentile(target[:, 2], cfg.in_rim_top_percentile))
    cont_h = z_rim - z_floor

    rim_pts = target[target[:, 2] >= z_rim - max(0.020, 0.30 * cont_h)]
    xy_ref = rim_pts[:, :2] if len(rim_pts) >= cfg.min_target_points else target[:, :2]
    rim_az_deg = _azimuth_coverage_deg(xy_ref)

    in_xy_hull = _points_in_hull_2d(obj[:, :2], xy_ref, margin_m=cfg.in_hull_margin_m)
    xy_hull_frac = float(np.mean(in_xy_hull))

    low_cutoff = float(np.percentile(obj[:, 2], 100.0 * cfg.in_lower_obj_fraction))
    low_mask = obj[:, 2] <= low_cutoff + 1e-6
    low_pts = obj[low_mask]
    low_in_xy_hull = in_xy_hull[low_mask]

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
        'rim_azimuth_deg': round(rim_az_deg, 1),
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

    # If the rim is heavily occluded (partial crescent < 200 deg), cannot enclose reliably -> UNKNOWN
    if rim_az_deg < cfg.in_min_rim_azimuth_deg and low_xy_frac < cfg.in_min_xy_hull_frac:
        return 'UNKNOWN', 'partially_occluded_container_rim', metrics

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
    prior_target_pts: Optional[np.ndarray] = None,
    use_temporal_prior: bool = False,
    curr_target_label: Optional[str] = None,
    prior_target_label: Optional[str] = None,
    valid_target_phrases: Optional[set[str]] = None,
    pose_binding_consistent: bool = False,
    background_pts: Optional[np.ndarray] = None,
    aperture_before_m: Optional[float] = None,
    aperture_after_m: Optional[float] = None,
    cfg: Optional[VerifierConfig] = None,
) -> VerifierResult:
    """Standalone temporal 3D geometric placement verifier."""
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

    if use_temporal_prior:
        target_clean, temp_status, abort_reason, temp_metrics = resolve_temporal_target(
            target_pts, prior_target_pts, cfg,
            curr_label=curr_target_label,
            prior_label=prior_target_label,
            valid_target_phrases=valid_target_phrases,
            pose_binding_consistent=pose_binding_consistent,
        )
        if abort_reason is not None or target_clean is None:
            return VerifierResult('UNKNOWN', rel, abort_reason or 'temporal_target_unresolved', temp_metrics)
    else:
        target_clean, tgt_err = clean_point_cloud(
            target_pts, min_points=cfg.min_target_points,
            mad_scale=cfg.outlier_mad_scale, min_extent_m=cfg.min_spatial_extent_m,
        )
        temp_metrics = {'temporal_status': 'disabled_v2'}
        if tgt_err is not None:
            return VerifierResult('UNKNOWN', rel, f'target_{tgt_err}', {
                **temp_metrics,
                'n_raw_target': 0 if target_pts is None else int(len(target_pts)),
            })

    if cfg.use_gripper_held_check and aperture_before_m is not None and aperture_before_m < HELD_MIN_M:
        return VerifierResult('VIOLATED', rel, 'nothing_held_at_release', {
            'aperture_before_m': float(aperture_before_m),
        })

    if rel == 'ON':
        verdict, reason, metrics = _verify_on(obj_clean, target_clean, cfg, background_pts=background_pts)
    else:
        verdict, reason, metrics = _verify_in(obj_clean, target_clean, cfg)

    metrics.update(temp_metrics)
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
    valid = [d for d in cands if d.get('confidence', 0.0) >= min_conf
             and d.get('position_3d') is not None and d.get('n_pts3d', 0) > 0]
    if not valid:
        return None
    if anchor_xyz is not None and len(valid) > 1:
        dists = [float(np.linalg.norm(np.asarray(d['position_3d'], dtype=np.float64) - anchor_xyz)) for d in valid]
        if min(dists) <= 0.35:
            return max(
                valid,
                key=lambda d: (
                    float(np.linalg.norm(np.asarray(d['position_3d'], dtype=np.float64) - anchor_xyz)) <= 0.35,
                    float(d['confidence']) - 1.5 * float(np.linalg.norm(np.asarray(d['position_3d'], dtype=np.float64) - anchor_xyz)),
                ),
            )
    return max(valid, key=lambda d: float(d['confidence']))


def _extract_background_points_from_ag(
    obs: dict,
    npz_data: Any,
    obj_dets_used: list[dict],
    tgt_dets_used: list[dict],
    anchor_obj: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Backproject non-object, non-target agentview pixels in local neighborhood around object."""
    if 'ag_depth' not in npz_data or 'ag_cam_pos' not in npz_data:
        return None
    ag_depth = npz_data['ag_depth']
    h, w = ag_depth.shape[:2]
    fg_mask = np.zeros((h, w), dtype=bool)
    for d in obj_dets_used + tgt_dets_used:
        mk = d.get('npz_mask_key', '')
        if mk.startswith('ag_') and mk in npz_data and npz_data[mk].shape[:2] == (h, w):
            fg_mask |= (npz_data[mk] > 0)
    # Also mask out any robot / unrelated high-conf detections isn't needed except fg; exclude all 'other' or just obj+tgt:
    # Restrict pixels via coarse screen ROI around obj/tgt bboxes to avoid backprojecting the whole room
    boxes = [d['bbox'] for d in obj_dets_used if d.get('bbox') and d.get('npz_mask_key', '').startswith('ag_')]
    if not boxes:
        return None
    x0 = max(0, int(min(b[0] for b in boxes)) - 40)
    y0 = max(0, int(min(b[1] for b in boxes)) - 40)
    x1 = min(w, int(max(b[2] for b in boxes)) + 40)
    y1 = min(h, int(max(b[3] for b in boxes)) + 40)
    bg_mask = np.zeros((h, w), dtype=np.uint8)
    bg_mask[y0:y1, x0:x1] = 1
    bg_mask[fg_mask] = 0
    if not np.any(bg_mask):
        return None
    fovy = float(npz_data['ag_cam_fovy'].item())
    K = npz_data['ag_cam_K'] if 'ag_cam_K' in npz_data else None
    pts = backproject_mask_points(bg_mask, ag_depth, npz_data['ag_cam_pos'], npz_data['ag_cam_mat'], fovy_deg=fovy, K=K)
    if anchor_obj is not None and len(pts) > 0:
        dxy = np.linalg.norm(pts[:, :2] - anchor_obj[:2], axis=1)
        pts = pts[dxy <= 0.25]
    return pts


def extract_policy_observations_temporal(
    obs: dict,
    npz_data: Any,
    *,
    min_conf: float = 0.25,
    weak_target_conf: float = 0.10,
    use_temporal_prior: bool = True,
) -> dict[str, Any]:
    """Extract current object, current target, optional pre-placement target prior, and background."""
    ee_pos = np.asarray(obs['ee_pos_m'], dtype=np.float64) if obs.get('ee_pos_m') is not None else None

    ag_obj_cands = [d for d in obs.get('ag_dets', []) if d.get('role') == 'obj']
    wr_obj_cands = [d for d in obs.get('wr_dets', []) if d.get('role') == 'obj']
    best_ag_obj = _select_best_detection(ag_obj_cands, anchor_xyz=ee_pos, min_conf=min_conf)
    best_wr_obj = _select_best_detection(wr_obj_cands, anchor_xyz=ee_pos, min_conf=min_conf)

    obj_parts, obj_sources, obj_dets_used = [], [], []
    anchor_obj = None
    if best_ag_obj is not None and best_wr_obj is not None:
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
        obj_dets_used.append(primary)
        if float(np.linalg.norm(p_pos - s_pos)) <= 0.12:
            obj_parts.append(np.asarray(npz_data[secondary['npz_pts_key']], dtype=np.float64))
            obj_sources.append(f'{stag}:{secondary["label"]}({secondary["confidence"]:.2f})')
            obj_dets_used.append(secondary)
    elif best_ag_obj is not None:
        anchor_obj = np.asarray(best_ag_obj['position_3d'], dtype=np.float64)
        obj_parts.append(np.asarray(npz_data[best_ag_obj['npz_pts_key']], dtype=np.float64))
        obj_sources.append(f'ag:{best_ag_obj["label"]}({best_ag_obj["confidence"]:.2f})')
        obj_dets_used.append(best_ag_obj)
    elif best_wr_obj is not None:
        anchor_obj = np.asarray(best_wr_obj['position_3d'], dtype=np.float64)
        obj_parts.append(np.asarray(npz_data[best_wr_obj['npz_pts_key']], dtype=np.float64))
        obj_sources.append(f'wr:{best_wr_obj["label"]}({best_wr_obj["confidence"]:.2f})')
        obj_dets_used.append(best_wr_obj)

    obj_pts = np.concatenate(obj_parts, axis=0) if obj_parts else None

    # Current target observation (without prior fallback: V2 uses strict min_conf=0.25;
    # V3 allows weak partially occluded current detection >= 0.10 ONLY if validated against prior!)
    ag_tgt_cands = [d for d in obs.get('ag_dets', []) if d.get('role') == 'container']
    wr_tgt_cands = [d for d in obs.get('wr_dets', []) if d.get('role') == 'container']

    eff_curr_min_conf = weak_target_conf if use_temporal_prior else min_conf
    best_ag_tgt = _select_best_detection(ag_tgt_cands, anchor_xyz=anchor_obj, min_conf=min_conf)
    if best_ag_tgt is None and use_temporal_prior:
        best_ag_tgt = _select_best_detection(ag_tgt_cands, anchor_xyz=anchor_obj, min_conf=eff_curr_min_conf)
    best_wr_tgt = _select_best_detection(wr_tgt_cands, anchor_xyz=anchor_obj, min_conf=min_conf)
    if best_wr_tgt is None and use_temporal_prior:
        best_wr_tgt = _select_best_detection(wr_tgt_cands, anchor_xyz=anchor_obj, min_conf=eff_curr_min_conf)

    curr_parts, curr_sources, tgt_dets_used = [], [], []
    curr_label = None
    if best_ag_tgt is not None:
        curr_parts.append(np.asarray(npz_data[best_ag_tgt['npz_pts_key']], dtype=np.float64))
        curr_sources.append(f'ag:{best_ag_tgt["label"]}({best_ag_tgt["confidence"]:.2f})')
        curr_label = best_ag_tgt['label']
        tgt_dets_used.append(best_ag_tgt)
        ag_tpos = np.asarray(best_ag_tgt['position_3d'], dtype=np.float64)
        if best_wr_tgt is not None and float(np.linalg.norm(ag_tpos - np.asarray(best_wr_tgt['position_3d'], dtype=np.float64))) <= 0.20:
            curr_parts.append(np.asarray(npz_data[best_wr_tgt['npz_pts_key']], dtype=np.float64))
            curr_sources.append(f'wr:{best_wr_tgt["label"]}({best_wr_tgt["confidence"]:.2f})')
            tgt_dets_used.append(best_wr_tgt)
    elif best_wr_tgt is not None:
        curr_parts.append(np.asarray(npz_data[best_wr_tgt['npz_pts_key']], dtype=np.float64))
        curr_sources.append(f'wr:{best_wr_tgt["label"]}({best_wr_tgt["confidence"]:.2f})')
        curr_label = best_wr_tgt['label']
        tgt_dets_used.append(best_wr_tgt)

    curr_target_pts = np.concatenate(curr_parts, axis=0) if curr_parts else None

    # Pre-placement target prior: prefer explicit pre_place_det_map (right before placement) if logged,
    # otherwise fall back to init_det_map.
    prior_target_pts = None
    prior_label = None
    prior_sources = []
    if use_temporal_prior:
        pre_map = obs.get('pre_place_det_map') or obs.get('init_det_map') or {}
        prior_src_tag = 'pre_place' if obs.get('pre_place_det_map') else 'init'
        # For pre_place_det_map, items can be list of multi-view/det entries or dict
        if isinstance(pre_map, list):
            p_cands = [d for d in pre_map if d.get('role') == 'container' and d.get('confidence', 0.0) >= 0.15 and d.get('n_pts3d', 0) > 0]
        else:
            p_cands = [dict(label=k, **v) for k, v in pre_map.items()
                       if v.get('role') == 'container' and v.get('confidence', 0.0) >= 0.15 and v.get('n_pts3d', 0) > 0]
        if p_cands:
            best_p = max(p_cands, key=lambda d: float(d.get('confidence', 0.0)))
            if best_p.get('npz_pts_key') in npz_data:
                prior_target_pts = np.asarray(npz_data[best_p['npz_pts_key']], dtype=np.float64)
                prior_label = best_p.get('concept_label') or best_p.get('label')
                prior_sources.append(f'{prior_src_tag}:{prior_label}({best_p["confidence"]:.2f})')

    bg_pts = _extract_background_points_from_ag(obs, npz_data, obj_dets_used, tgt_dets_used, anchor_obj)

    return {
        'obj_pts': obj_pts,
        'curr_target_pts': curr_target_pts,
        'prior_target_pts': prior_target_pts,
        'curr_target_label': curr_label,
        'prior_target_label': prior_label,
        'valid_target_phrases': set(obs.get('container_phrases') or []),
        'background_pts': bg_pts,
        'info': {
            'obj_sources': obj_sources,
            'curr_target_sources': curr_sources,
            'prior_target_sources': prior_sources,
        },
    }


def verify_observation(
    obs: dict,
    npz_data: Any,
    *,
    cfg: Optional[VerifierConfig] = None,
    use_temporal_prior: bool = True,
) -> VerifierResult:
    """Verify a policy-accessible observation packet (V2 when use_temporal_prior=False, V3 when True)."""
    pkt = extract_policy_observations_temporal(obs, npz_data, use_temporal_prior=use_temporal_prior)
    res = verify_placement_geometry(
        pkt['obj_pts'],
        pkt['curr_target_pts'],
        relation=obs.get('relation_param'),
        instruction=obs.get('instruction', ''),
        prior_target_pts=pkt['prior_target_pts'],
        use_temporal_prior=use_temporal_prior,
        curr_target_label=pkt['curr_target_label'],
        prior_target_label=pkt['prior_target_label'],
        valid_target_phrases=pkt['valid_target_phrases'],
        background_pts=pkt['background_pts'],
        aperture_before_m=obs.get('aperture_before_m'),
        aperture_after_m=obs.get('aperture_after_m'),
        cfg=cfg,
    )
    res.metrics.update(pkt['info'])
    return res
