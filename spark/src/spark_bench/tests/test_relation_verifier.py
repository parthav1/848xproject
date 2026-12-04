"""Sprint 11 & Sprint 11.1 synthetic 3D unit tests + CP3 efficiency verification."""
from __future__ import annotations

import json
import os
import time
import tracemalloc
from pathlib import Path

import numpy as np

from spark_bench.libero_pro.perception.relation_verifier import (
    VerifierResult,
    _min_xy_distance,
    _min_xy_distance_bruteforce,
    backproject_mask_points,
    parse_relation,
    verify_placement_geometry,
)


def _sample_box_points(center, half_extents, n=120, seed=0):
    rng = np.random.default_rng(seed)
    c = np.asarray(center, dtype=np.float64)
    h = np.asarray(half_extents, dtype=np.float64)
    return rng.uniform(c - h, c + h, size=(n, 3))


def _sample_surface_slab(center, half_xy, z_top=0.0, thickness=0.02, n=250, seed=1):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(center[0] - half_xy[0], center[0] + half_xy[0], size=n)
    ys = rng.uniform(center[1] - half_xy[1], center[1] + half_xy[1], size=n)
    zs = rng.uniform(z_top - thickness, z_top, size=n)
    return np.stack([xs, ys, zs], axis=1)


def _sample_cylindrical_bowl(center_xy=(0.0, 0.0), z_floor=0.0, height=0.10,
                             inner_r=0.09, outer_r=0.11, n_wall=240, n_base=160,
                             theta_range=(0.0, 2.0 * np.pi), seed=2):
    """Unambiguous circular bowl (or angularly occluded arc when theta_range < 2*pi)."""
    rng = np.random.default_rng(seed)
    cx, cy = center_xy
    lo_th, hi_th = theta_range
    r_b = outer_r * np.sqrt(rng.uniform(0.0, 1.0, size=n_base))
    th_b = rng.uniform(lo_th, hi_th, size=n_base)
    base = np.stack([cx + r_b * np.cos(th_b), cy + r_b * np.sin(th_b),
                     rng.uniform(z_floor, z_floor + 0.01, size=n_base)], axis=1)
    r_w = rng.uniform(inner_r, outer_r, size=n_wall)
    th_w = rng.uniform(lo_th, hi_th, size=n_wall)
    wall = np.stack([cx + r_w * np.cos(th_w), cy + r_w * np.sin(th_w),
                     rng.uniform(z_floor + 0.01, z_floor + height, size=n_wall)], axis=1)
    return np.concatenate([base, wall], axis=0)


def _record_case(name: str, obj_pts, target_pts, relation: str, instruction: str,
                 expected: str, res: VerifierResult, *,
                 prior_target_pts=None, background_pts=None, suite_dir='results/sprint11_1_unit_tests'):
    out_dir = Path(os.environ.get('SPRINT11_UNIT_OUT', suite_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_kwargs = dict(
        obj_pts=np.zeros((0, 3), dtype=np.float64) if obj_pts is None else np.asarray(obj_pts, dtype=np.float64),
        target_pts=np.zeros((0, 3), dtype=np.float64) if target_pts is None else np.asarray(target_pts, dtype=np.float64),
    )
    if prior_target_pts is not None:
        save_kwargs['prior_target_pts'] = np.asarray(prior_target_pts, dtype=np.float64)
    if background_pts is not None:
        save_kwargs['background_pts'] = np.asarray(background_pts, dtype=np.float64)
    np.savez_compressed(out_dir / f'{name}_inputs.npz', **save_kwargs)
    meta = {
        'test_case': name,
        'relation_arg': relation,
        'instruction': instruction,
        'expected_verdict': expected,
        'observed_verdict': res.verdict,
        'resolved_relation': res.relation,
        'reason': res.reason,
        'metrics': res.metrics,
        'passed': res.verdict == expected,
    }
    (out_dir / f'{name}.json').write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------------
# Sprint 11 original tests (preserved)
# ---------------------------------------------------------------------------

def test_1_object_supported_on_surface():
    target = _sample_surface_slab((0.0, 0.0), (0.15, 0.15), z_top=0.80, thickness=0.02, seed=10)
    obj = _sample_box_points((0.02, -0.01, 0.84), (0.04, 0.04, 0.04), n=120, seed=11)
    res = verify_placement_geometry(
        obj, target, relation=None,
        instruction='Put the plate on the stove',
        aperture_before_m=0.04, aperture_after_m=0.079,
    )
    assert res.relation == 'ON'
    assert res.verdict == 'VERIFIED', res


def test_2_object_floating_above_surface():
    target = _sample_surface_slab((0.0, 0.0), (0.15, 0.15), z_top=0.80, thickness=0.02, seed=20)
    obj = _sample_box_points((0.02, -0.01, 0.96), (0.04, 0.04, 0.04), n=120, seed=21)
    res = verify_placement_geometry(
        obj, target, relation='on',
        instruction='Put the plate on the stove',
        aperture_before_m=0.04, aperture_after_m=0.079,
    )
    assert res.verdict == 'VIOLATED', res
    assert res.reason == 'object_floating_above_surface'


def test_3_object_correctly_inside_container():
    bowl = _sample_cylindrical_bowl((0.10, -0.10), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11, seed=30)
    obj = _sample_box_points((0.10, -0.10, 0.845), (0.035, 0.035, 0.035), n=140, seed=31)
    res = verify_placement_geometry(
        obj, bowl, relation=None,
        instruction='Open the top layer of the drawer and put the item inside',
        aperture_before_m=0.04, aperture_after_m=0.079,
    )
    assert res.relation == 'IN'
    assert res.verdict == 'VERIFIED', res


def test_4_object_outside_container_but_inside_xy_aabb():
    bowl = _sample_cylindrical_bowl((0.0, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11, seed=40)
    obj = _sample_box_points((0.092, 0.092, 0.84), (0.015, 0.015, 0.035), n=120, seed=41)
    res = verify_placement_geometry(
        obj, bowl, relation='in',
        instruction='put the item in the container',
        aperture_before_m=0.03, aperture_after_m=0.079,
    )
    assert res.verdict == 'VIOLATED', res


def test_5_missing_or_insufficient_depth_evidence():
    target = _sample_surface_slab((0.0, 0.0), (0.15, 0.15), z_top=0.80, seed=50)
    sparse_obj = _sample_box_points((0.0, 0.0, 0.83), (0.02, 0.02, 0.02), n=5, seed=51)
    res_sparse = verify_placement_geometry(sparse_obj, target, relation='on', instruction='put object on surface')
    assert res_sparse.verdict == 'UNKNOWN', res_sparse

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[20:40, 20:40] = 1
    bad_depth = np.full((64, 64), np.nan, dtype=np.float32)
    pts_bad = backproject_mask_points(mask, bad_depth, np.zeros(3), np.eye(3), fovy_deg=45.0)
    res_nan = verify_placement_geometry(pts_bad, target, relation='in', instruction='put object in container')
    assert res_nan.verdict == 'UNKNOWN', res_nan


def test_6_identical_xy_different_z_relationships():
    bowl = _sample_cylindrical_bowl((0.0, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11, seed=60)
    base_obj = _sample_box_points((0.0, 0.0, 0.845), (0.03, 0.03, 0.035), n=120, seed=61)
    obj_inside = base_obj.copy()
    obj_above = base_obj.copy()
    obj_above[:, 2] += 0.12
    assert np.allclose(obj_inside[:, :2], obj_above[:, :2])

    res_in = verify_placement_geometry(obj_inside, bowl, relation='in', instruction='put object in bowl')
    res_above = verify_placement_geometry(obj_above, bowl, relation='in', instruction='put object in bowl')
    assert res_in.verdict == 'VERIFIED' and res_above.verdict == 'VIOLATED'

    slab = _sample_surface_slab((0.0, 0.0), (0.15, 0.15), z_top=0.80, thickness=0.02, seed=62)
    obj_on = _sample_box_points((0.0, 0.0, 0.84), (0.04, 0.04, 0.04), n=120, seed=63)
    obj_below = obj_on.copy()
    obj_below[:, 2] -= 0.16
    assert np.allclose(obj_on[:, :2], obj_below[:, :2])

    res_on = verify_placement_geometry(obj_on, slab, relation='on', instruction='put object on plate')
    res_below = verify_placement_geometry(obj_below, slab, relation='on', instruction='put object on plate')
    assert res_on.verdict == 'VERIFIED' and res_below.verdict == 'VIOLATED'


def test_relation_parsing_param_and_instruction():
    assert parse_relation('on', 'put bottle in bowl') == 'ON'
    assert parse_relation(None, 'Open the top layer of the drawer and put the item inside') == 'IN'
    assert parse_relation(None, 'Put the plate on the top of the drawer') == 'ON'
    assert parse_relation(None, 'put the wine bottle in the bowl') == 'IN'
    assert parse_relation(None, 'Put the object on the rack') == 'ON'


# ---------------------------------------------------------------------------
# Sprint 11.1 CP1 mandatory tests: local ON support geometry
# ---------------------------------------------------------------------------

def test_cp1_1_object_floating_2_5cm_above_visible_surface():
    target = _sample_surface_slab((0.0, 0.0), (0.15, 0.15), z_top=0.80, thickness=0.02, n=300, seed=101)
    # Center 0.855 with half_z=0.03 => z_bot = 0.825 (+2.5 cm above z_top=0.80)
    obj = _sample_box_points((0.0, 0.0, 0.855), (0.04, 0.04, 0.03), n=180, seed=102)
    res = verify_placement_geometry(obj, target, relation='on', instruction='put object on surface')
    _record_case('cp1_test1_float_2_5cm', obj, target, 'on', 'put object on surface', 'VIOLATED', res)
    assert res.verdict == 'VIOLATED', res
    assert res.reason == 'object_floating_above_surface'


def test_cp1_2_object_between_separated_rails():
    rail_left = _sample_surface_slab((0.0, -0.11), (0.15, 0.03), z_top=0.80, thickness=0.02, n=180, seed=111)
    rail_right = _sample_surface_slab((0.0, +0.11), (0.15, 0.03), z_top=0.80, thickness=0.02, n=180, seed=112)
    rails = np.concatenate([rail_left, rail_right], axis=0)
    # Object sits strictly inside the empty 16 cm gap [-0.08, +0.08] with zero support beneath it
    obj = _sample_box_points((0.0, 0.0, 0.82), (0.04, 0.04, 0.02), n=160, seed=113)

    # 2a: Observable empty gap (visible lower floor in [-0.07, +0.07] at z=0.65) -> VIOLATED
    gap_floor = _sample_surface_slab((0.0, 0.0), (0.10, 0.06), z_top=0.65, thickness=0.01, n=120, seed=114)
    res_obs = verify_placement_geometry(
        obj, rails, relation='on', instruction='put object on rails', background_pts=gap_floor,
    )
    _record_case('cp1_test2a_rails_observable_gap', obj, rails, 'on', 'put object on rails', 'VIOLATED', res_obs, background_pts=gap_floor)
    assert res_obs.verdict == 'VIOLATED', res_obs
    assert res_obs.verdict != 'VERIFIED'

    # 2b: Gap NOT observable (no background depth below rails) -> UNKNOWN, never VERIFIED
    res_unobs = verify_placement_geometry(
        obj, rails, relation='on', instruction='put object on rails', background_pts=None,
    )
    _record_case('cp1_test2b_rails_unobservable_gap', obj, rails, 'on', 'put object on rails', 'UNKNOWN', res_unobs)
    assert res_unobs.verdict == 'UNKNOWN', res_unobs
    assert res_unobs.verdict != 'VERIFIED'


def test_cp1_3_object_resting_correctly_on_visible_surface():
    target = _sample_surface_slab((0.0, 0.0), (0.15, 0.15), z_top=0.80, thickness=0.02, n=300, seed=121)
    obj = _sample_box_points((0.0, 0.0, 0.825), (0.04, 0.04, 0.025), n=180, seed=122)  # z_bot = 0.80
    res = verify_placement_geometry(obj, target, relation='on', instruction='put object on surface')
    _record_case('cp1_test3_on_visible_surface', obj, target, 'on', 'put object on surface', 'VERIFIED', res)
    assert res.verdict == 'VERIFIED', res


def test_cp1_4_supporting_surface_heavily_occluded():
    full_prior = _sample_surface_slab((0.0, 0.0), (0.15, 0.15), z_top=0.80, thickness=0.02, n=400, seed=131)
    # Current view heavily occluded directly underneath the placed object ([-0.06, +0.06]^2)
    occluded_curr = full_prior[np.maximum(np.abs(full_prior[:, 0]), np.abs(full_prior[:, 1])) >= 0.06]
    obj = _sample_box_points((0.0, 0.0, 0.825), (0.05, 0.05, 0.025), n=180, seed=132)

    # 4a: Without temporal prior (V2) -> UNKNOWN
    res_v2 = verify_placement_geometry(
        obj, occluded_curr, relation='on', instruction='put object on surface', use_temporal_prior=False,
    )
    _record_case('cp1_test4a_occluded_no_prior', obj, occluded_curr, 'on', 'put object on surface', 'UNKNOWN', res_v2)
    assert res_v2.verdict == 'UNKNOWN', res_v2

    # 4b: With validated aligned temporal prior (V3) -> VERIFIED
    res_v3 = verify_placement_geometry(
        obj, occluded_curr, relation='on', instruction='put object on surface',
        prior_target_pts=full_prior, use_temporal_prior=True,
    )
    _record_case('cp1_test4b_occluded_with_prior', obj, occluded_curr, 'on', 'put object on surface', 'VERIFIED', res_v3, prior_target_pts=full_prior)
    assert res_v3.verdict == 'VERIFIED', res_v3


# ---------------------------------------------------------------------------
# Sprint 11.1 CP2 mandatory tests: temporal target geometry
# ---------------------------------------------------------------------------

def test_cp2_1_occluded_container_rim_with_full_prior_inside():
    full_bowl = _sample_cylindrical_bowl((0.0, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11, seed=201)
    # Post-placement rim is heavily occluded: only 120 deg front arc visible
    occluded_bowl = _sample_cylindrical_bowl(
        (0.0, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11,
        theta_range=(-0.6, 1.4), n_wall=100, n_base=60, seed=202,
    )
    obj_inside = _sample_box_points((0.0, 0.0, 0.845), (0.035, 0.035, 0.035), n=150, seed=203)

    # Without prior (V2), occluded crescent rim cannot verify -> UNKNOWN
    res_no_prior = verify_placement_geometry(
        obj_inside, occluded_bowl, relation='in', instruction='put object in bowl', use_temporal_prior=False,
    )
    assert res_no_prior.verdict == 'UNKNOWN', res_no_prior

    # With aligned temporal prior (V3) -> full rim restored -> VERIFIED
    res_v3 = verify_placement_geometry(
        obj_inside, occluded_bowl, relation='in', instruction='put object in bowl',
        prior_target_pts=full_bowl, use_temporal_prior=True,
        curr_target_label='bowl', prior_target_label='bowl',
    )
    _record_case('cp2_test1_occluded_rim_inside', obj_inside, occluded_bowl, 'in', 'put object in bowl', 'VERIFIED', res_v3, prior_target_pts=full_bowl)
    assert res_v3.verdict == 'VERIFIED', res_v3


def test_cp2_2_same_container_geometry_object_outside():
    full_bowl = _sample_cylindrical_bowl((0.0, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11, seed=201)
    occluded_bowl = _sample_cylindrical_bowl(
        (0.0, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11,
        theta_range=(-0.6, 1.4), n_wall=100, n_base=60, seed=202,
    )
    obj_outside = _sample_box_points((0.095, 0.095, 0.845), (0.015, 0.015, 0.035), n=150, seed=213)
    res = verify_placement_geometry(
        obj_outside, occluded_bowl, relation='in', instruction='put object in bowl',
        prior_target_pts=full_bowl, use_temporal_prior=True,
        curr_target_label='bowl', prior_target_label='bowl',
    )
    _record_case('cp2_test2_occluded_rim_outside', obj_outside, occluded_bowl, 'in', 'put object in bowl', 'VIOLATED', res, prior_target_pts=full_bowl)
    assert res.verdict == 'VIOLATED', res


def test_cp2_3_target_moved_after_initial_observation():
    prior_bowl = _sample_cylindrical_bowl((0.0, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11, seed=221)
    # Target moved 16 cm along +X after prior observation
    moved_curr_bowl = _sample_cylindrical_bowl((0.16, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11, seed=222)
    obj = _sample_box_points((0.16, 0.0, 0.845), (0.035, 0.035, 0.035), n=150, seed=223)

    res = verify_placement_geometry(
        obj, moved_curr_bowl, relation='in', instruction='put object in bowl',
        prior_target_pts=prior_bowl, use_temporal_prior=True,
        curr_target_label='bowl', prior_target_label='bowl',
    )
    _record_case('cp2_test3_target_moved', obj, moved_curr_bowl, 'in', 'put object in bowl', 'UNKNOWN', res, prior_target_pts=prior_bowl)
    assert res.verdict == 'UNKNOWN', res
    assert res.reason == 'target_moved_or_inconsistent_prior'


def test_cp2_4_missing_or_inconsistent_prior_geometry():
    # 4a: Missing prior on occluded rim -> UNKNOWN
    occluded_bowl = _sample_cylindrical_bowl(
        (0.0, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11,
        theta_range=(-0.5, 1.3), n_wall=100, n_base=60, seed=231,
    )
    obj = _sample_box_points((0.0, 0.0, 0.845), (0.035, 0.035, 0.035), n=150, seed=232)
    res_missing = verify_placement_geometry(
        obj, occluded_bowl, relation='in', instruction='put object in bowl',
        prior_target_pts=None, use_temporal_prior=True,
    )
    _record_case('cp2_test4a_missing_prior_occluded', obj, occluded_bowl, 'in', 'put object in bowl', 'UNKNOWN', res_missing)
    assert res_missing.verdict == 'UNKNOWN', res_missing

    # 4b: Inconsistent prior identity -> UNKNOWN
    full_bowl = _sample_cylindrical_bowl((0.0, 0.0), z_floor=0.80, height=0.10, inner_r=0.09, outer_r=0.11, seed=233)
    res_mismatch = verify_placement_geometry(
        obj, occluded_bowl, relation='in', instruction='put object in bowl',
        prior_target_pts=full_bowl, use_temporal_prior=True,
        curr_target_label='bowl', prior_target_label='drawer',
    )
    _record_case('cp2_test4b_inconsistent_prior_label', obj, occluded_bowl, 'in', 'put object in bowl', 'UNKNOWN', res_mismatch, prior_target_pts=full_bowl)
    assert res_mismatch.verdict == 'UNKNOWN', res_mismatch
    assert res_mismatch.reason == 'inconsistent_prior_identity'


# ---------------------------------------------------------------------------
# Sprint 11.1 CP3: cKDTree efficiency & numerical equivalence vs brute force
# ---------------------------------------------------------------------------

def test_cp3_ckdtree_accuracy_and_efficiency():
    rng = np.random.default_rng(300)
    # 1. Numerical exactness against brute-force pairwise distances (N=4000 x M=1500)
    q = rng.uniform(-1.0, 1.0, size=(4000, 2))
    r = rng.uniform(-1.0, 1.0, size=(1500, 2))

    tracemalloc.start()
    t0_bf = time.perf_counter()
    d_bf = _min_xy_distance_bruteforce(q, r)
    dt_bf = time.perf_counter() - t0_bf
    _, peak_bf = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t0_kd = time.perf_counter()
    d_kd = _min_xy_distance(q, r)
    dt_kd = time.perf_counter() - t0_kd
    _, peak_kd = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    max_abs_err = float(np.max(np.abs(d_bf - d_kd)))
    assert max_abs_err < 1e-12, f'Distance mismatch: {max_abs_err}'

    # 2. Scale benchmark matching dense 50,000-point wrist mask queries
    q_big = rng.uniform(-1.0, 1.0, size=(50000, 2))
    r_big = rng.uniform(-1.0, 1.0, size=(10000, 2))
    tracemalloc.start()
    t0_big = time.perf_counter()
    d_big = _min_xy_distance(q_big, r_big)
    dt_big = time.perf_counter() - t0_big
    _, peak_big = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(d_big) == 50000 and dt_big < 0.5

    out_dir = Path(os.environ.get('SPRINT11_UNIT_OUT', 'results/sprint11_1_unit_tests'))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        'equivalence_n_query': 4000,
        'equivalence_n_ref': 1500,
        'max_abs_diff': max_abs_err,
        'brute_force_time_ms': round(dt_bf * 1000.0, 3),
        'brute_force_peak_mb': round(peak_bf / (1024 * 1024), 3),
        'ckdtree_time_ms': round(dt_kd * 1000.0, 3),
        'ckdtree_peak_mb': round(peak_kd / (1024 * 1024), 3),
        'large_scale_50k_x_10k_time_ms': round(dt_big * 1000.0, 3),
        'large_scale_50k_x_10k_peak_mb': round(peak_big / (1024 * 1024), 3),
    }
    (out_dir / 'cp3_efficiency.json').write_text(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# Sprint 12 CP0 regression test: asymmetric overlap != pose consistency
# ---------------------------------------------------------------------------

def test_cp0_translated_large_plane_small_overlapping_patch():
    prior_plane = _sample_surface_slab((0.0, 0.0), (0.25, 0.25), z_top=0.80, thickness=0.02, n=900, seed=401)
    translated_plane = prior_plane.copy()
    translated_plane[:, 0] += 0.06
    small_curr_patch = _sample_surface_slab((0.08, 0.0), (0.06, 0.06), z_top=0.80, thickness=0.02, n=120, seed=402)
    obj = _sample_box_points((0.08, 0.0, 0.825), (0.04, 0.04, 0.025), n=160, seed=403)

    res = verify_placement_geometry(
        obj, small_curr_patch, relation='on', instruction='put object on tray',
        prior_target_pts=prior_plane, use_temporal_prior=True,
        curr_target_label='tray', prior_target_label='tray',
    )
    _record_case(
        'cp0_regression_translated_plane_small_patch', obj, small_curr_patch,
        'on', 'put object on tray', 'UNKNOWN', res,
        prior_target_pts=prior_plane, suite_dir='results/sprint12_unit_tests',
    )
    assert res.metrics['target_identity_ok'] is True
    assert res.metrics['surface_overlap_ok'] is True
    assert res.metrics['temporal_med_dist_m'] <= 0.02
    assert res.metrics['pose_consistency_ok'] is False
    assert res.verdict == 'UNKNOWN', res
    assert res.reason == 'ambiguous_pose_partial_overlap'
