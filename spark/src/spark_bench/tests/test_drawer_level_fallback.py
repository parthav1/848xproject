"""Geometry band fallback in the drawer handler when SAM3 returns no handle mask.

In ~3/5 LIBERO-PRO t0 trials SAM3 detects no drawer handle; the plan's region phrase ("bottom drawer")
then binds to the cabinet-face centroid (~10 cm too high) and the arm opens the wrong drawer. The
fallback must instead place the aim at the named level's geometric band on the cabinet face.
"""
import numpy as np
from types import SimpleNamespace as N

from spark_bench.libero_pro.primitives.drawer import _choose_handle, _cabinet_face_xy


def _cabinet_pts(z_lo, z_hi, x=0.1, y=-0.16):
    span = (z_hi - z_lo) / 0.96
    zs = np.linspace(z_lo - 0.02 * span, z_hi + 0.02 * span, 501)
    return np.column_stack([np.full(501, x), np.full(501, y), zs])


def _executor(det_map, cab_pts=None, on=True):
    sam3 = N(_backproject_mask=lambda *a: cab_pts) if cab_pts is not None else None
    return N(
        sam3=sam3,
        depth=np.zeros((2, 2)) if cab_pts is not None else None,
        cam_pos=None, cam_mat=None, cam_fovy=None, cam_w=0, cam_h=0,
        det_map=det_map, cfg=N(drawer_band_fallback=on),
    )


def _region_only_det_map():
    # Mirrors a failing t0 trial: only region phrases, NO handle. "bottom drawer" sits at the face
    # centroid (z~1.06, the top/middle band), "drawer" higher still.
    return {
        'wooden cabinet': N(mask=np.ones((2, 2)), position_3d=np.array([0.10, -0.24, 1.02])),
        'bottom drawer': N(position_3d=np.array([0.099, -0.157, 1.062]), confidence=0.5),
        'drawer': N(position_3d=np.array([0.075, -0.247, 1.128]), confidence=0.5),
    }


def test_fallback_places_bottom_aim_in_the_bottom_band_not_the_face_centroid():
    # Cabinet face spans z 0.92..1.128 (full face). Bottom band center ~0.96, well below the
    # region-phrase centroid at 1.062.
    dm = _region_only_det_map()
    ex = _executor(dm, cab_pts=_cabinet_pts(0.92, 1.128))
    hp, top_z, clusters, used = _choose_handle(ex, {'keypoint_label': 'bottom drawer'}, 'bottom', False)
    assert clusters == [], "no handle should be clustered in the region-only map"
    assert hp is not None
    # The fix: aim far below the 1.062 region centroid, in the bottom third.
    assert hp[2] < 1.0, f"bottom aim z={hp[2]:.3f} should be in the lower band, not the face centroid"
    assert 0.93 <= hp[2] <= 0.99, f"bottom aim z={hp[2]:.3f} out of expected bottom band"
    # XY from the front face (the region phrase), not drifted.
    assert abs(hp[0] - 0.099) < 0.05 and abs(hp[1] - (-0.157)) < 0.05
    assert used is True, "the band fallback must report used_fallback=True"


def test_level_ordering_bottom_below_middle_below_top():
    pts = _cabinet_pts(0.92, 1.128)
    zb = _choose_handle(_executor(_region_only_det_map(), pts), {'keypoint_label': 'bottom drawer'}, 'bottom', False)[0][2]
    zm = _choose_handle(_executor(_region_only_det_map(), pts), {'keypoint_label': 'bottom drawer'}, 'middle', False)[0][2]
    zt = _choose_handle(_executor(_region_only_det_map(), pts), {'keypoint_label': 'bottom drawer'}, 'top', False)[0][2]
    assert zb < zm < zt, f"expected bottom<middle<top, got {zb:.3f},{zm:.3f},{zt:.3f}"


def test_no_cabinet_mask_keeps_the_old_region_phrase_fallback():
    # Without a cabinet mask there is no band; the handler must fall back to the region phrase (old
    # behavior), not crash or return None.
    dm = {'bottom drawer': N(position_3d=np.array([0.099, -0.157, 1.062]), confidence=0.5)}
    ex = _executor(dm, cab_pts=None)
    hp, top_z, clusters, used = _choose_handle(ex, {'keypoint_label': 'bottom drawer'}, 'bottom', False)
    assert hp is not None
    assert abs(hp[2] - 1.062) < 1e-6, "with no cabinet mask, keep the region-phrase z"


def test_detected_handle_still_wins_over_the_fallback():
    # When a handle IS detected at the bottom, the cluster path must be used (fallback not triggered).
    dm = _region_only_det_map()
    dm['drawer handle'] = N(position_3d=np.array([0.06, -0.13, 0.954]), confidence=0.9)
    ex = _executor(dm, cab_pts=_cabinet_pts(0.92, 1.128))
    hp, top_z, clusters, used = _choose_handle(ex, {'keypoint_label': 'bottom drawer'}, 'bottom', False)
    assert len(clusters) >= 1
    assert abs(hp[2] - 0.954) < 0.04, f"should use the detected bottom handle z, got {hp[2]:.3f}"
    assert used is False, "detected-handle path must not report the fallback"


def test_flag_off_keeps_the_region_phrase_centroid():
    ex = _executor(_region_only_det_map(), cab_pts=_cabinet_pts(0.92, 1.128), on=False)
    hp, _, _, used = _choose_handle(ex, {'keypoint_label': 'bottom drawer'}, 'bottom', False)
    assert abs(hp[2] - 1.062) < 1e-6
    assert used is False, "flag off must not report the fallback"


def test_no_drawer_phrase_detected_keeps_old_path():
    # Label not in det_map -> no face xy -> no geometry fallback; the old fallback also finds nothing.
    ex = _executor(_region_only_det_map(), cab_pts=_cabinet_pts(0.92, 1.128))
    hp, _, _, used = _choose_handle(ex, {'keypoint_label': 'microwave'}, 'bottom', False)
    assert hp is None


def test_cabinet_face_xy_is_the_drawer_phrase_xy():
    xy = _cabinet_face_xy(_executor(_region_only_det_map()), {'keypoint_label': 'bottom drawer'})
    assert abs(xy[0] - 0.099) < 1e-6 and abs(xy[1] - (-0.157)) < 1e-6
    assert _cabinet_face_xy(_executor({}), {'keypoint_label': 'bottom drawer'}) is None


def test_protrude_along_pull_moves_the_aim_onto_the_bar():
    from spark_bench.libero_pro.primitives.drawer import _protrude_along_pull
    # Centroid at y=-0.171; pull opens toward +y. Shift +3.5 cm -> y=-0.136, matching a detected handle.
    hp = _protrude_along_pull(np.array([0.09, -0.171, 0.95]), np.array([0.0, 1.0, 0.0]), 0.035)
    assert abs(hp[1] - (-0.136)) < 1e-6
    assert abs(hp[0] - 0.09) < 1e-6, "x unchanged for a +y pull"
    assert abs(hp[2] - 0.95) < 1e-6, "z is never changed by the protrusion shift"
    # A -x pull shifts x only.
    hp2 = _protrude_along_pull(np.array([0.2, 0.0, 0.95]), np.array([-1.0, 0.0, 0.0]), 0.035)
    assert abs(hp2[0] - 0.165) < 1e-6 and abs(hp2[1]) < 1e-6

