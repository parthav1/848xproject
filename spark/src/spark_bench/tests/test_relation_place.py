"""Sprint 15 goal-conditioned placement controller target math (keypoint._container_support,
_held_radius). The full _relation_place loop drives the sim, so it is exercised in the dev A/B, not here;
these tests lock the geometry that decides the drop point and the centring margin.
"""
import numpy as np
from types import SimpleNamespace as N

from spark_bench.libero_pro.primitives.keypoint import _container_support, _held_radius


class _Sam3:
    def __init__(self, pts):
        self._pts = pts

    def _backproject_mask(self, *a):
        return self._pts


def _executor(pts, volume=False):
    return N(sam3=_Sam3(pts), depth=np.zeros((2, 2)), cam_pos=None, cam_mat=None,
             cam_fovy=None, cam_w=0, cam_h=0, cfg=N(place_centre_volume=volume))


def _disc(cx, cy, z, r, n=400):
    rng = np.random.default_rng(0)
    ang = rng.uniform(0, 2 * np.pi, n)
    rad = r * np.sqrt(rng.uniform(0, 1, n))
    return np.column_stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang), np.full(n, z)])


def test_support_centre_and_radius_for_a_short_bowl():
    # A short bowl (flat disc at one z): _top_surface returns None (<10 cm), but _container_support must
    # still give the surface centre and a sane radius.
    pts = _disc(-0.11, 0.01, 0.92, 0.05)
    det = N(mask=np.ones((2, 2)))
    sup = _container_support(_executor(pts), det)
    assert sup is not None
    centre, z, radius = sup
    assert abs(centre[0] - (-0.11)) < 0.01 and abs(centre[1] - 0.01) < 0.01
    assert abs(z - 0.92) < 0.005
    assert 0.03 <= radius <= 0.06, f"disc r=0.05 -> support radius {radius:.3f}"


def test_support_radius_clipped_to_container_range():
    # A huge flat surface must clip to 12 cm (never release "anywhere on the table").
    pts = _disc(0.0, 0.0, 0.90, 0.40)
    sup = _container_support(_executor(pts), N(mask=np.ones((2, 2))))
    assert sup is not None and sup[2] <= 0.12 + 1e-9


def test_support_surface_z_comes_from_the_bound_position_not_mask_top():
    # The surface Z must be the detection's trusted bound z, NOT the mask's 95th percentile (which
    # over-reads a bowl rim by ~10 cm and topples a tall object). Mask top ~1.15, bound z 0.95 -> expect 0.95.
    low = _disc(0.03, -0.24, 0.95, 0.08, n=300)
    top = _disc(0.03, -0.24, 1.15, 0.06, n=200)
    pts = np.vstack([low, top])
    det = N(mask=np.ones((2, 2)), position_3d=np.array([0.03, -0.24, 0.95]))
    sup = _container_support(_executor(pts), det)
    assert sup is not None
    assert abs(sup[1] - 0.95) < 1e-6, f"surface z should be the bound z 0.95, got {sup[1]:.3f}"
    # centre/radius still come from the top band
    assert abs(sup[0][0] - 0.03) < 0.02 and abs(sup[0][1] - (-0.24)) < 0.02


def test_support_centre_from_top_band_for_a_tall_container():
    low = _disc(0.03, -0.24, 0.95, 0.08, n=300)
    top = _disc(0.10, -0.20, 1.15, 0.06, n=200)   # top band centre offset from the low band
    pts = np.vstack([low, top])
    det = N(mask=np.ones((2, 2)), position_3d=np.array([0.05, -0.22, 0.95]))
    sup = _container_support(_executor(pts), det)
    assert sup is not None
    # xy centre tracks the TOP band (where the object rests), ~ (0.10,-0.20)
    assert abs(sup[0][0] - 0.10) < 0.02 and abs(sup[0][1] - (-0.20)) < 0.02


def test_support_none_without_mask():
    assert _container_support(N(sam3=None, depth=None), N(mask=None)) is None


def test_held_radius_defaults_without_grasp_points():
    assert abs(_held_radius(N()) - 0.02) < 1e-9


def test_held_radius_from_grasp_points():
    pts = _disc(0.0, 0.0, 1.0, 0.03)
    ex = N(last_grasp_pts=pts)
    r = _held_radius(ex)
    assert 0.02 <= r <= 0.04, f"disc r=0.03 -> held radius {r:.3f}"


def test_observe_held_picks_instance_nearest_ee_and_none_when_missing(monkeypatch):
    """Adversarial: two instances of the picked label; the one under the EE must win (not the first / highest
    score). A missing label must return None (no silent fallback to the EE)."""
    from spark_bench.libero_pro.primitives._common import observe_label_xy
    import spark_bench.libero_pro.perception as perception
    far, near = _disc(0.30, 0.30, 1.0, 0.03), _disc(0.05, -0.02, 1.0, 0.03)
    clouds = {'far': far, 'near': near}

    class _S:
        def _backproject_mask(self, mask, *a):
            return clouds[mask]
    dets = [N(label='Bowl', mask='far'), N(label='bowl', mask='near'), N(label='plate', mask='far')]
    monkeypatch.setattr(perception, 'redetect_agentview', lambda *a, **k: N(dets=dets, depth=None))
    ex = N(env=None, sam3=_S(), prompts_for_refresh=['bowl'], cfg=None, last_pick_label='bowl',
           cam_pos=None, cam_mat=None, cam_fovy=None, cam_w=0, cam_h=0)
    xy = observe_label_xy(ex, 'bowl', np.array([0.04, -0.01]))
    assert np.allclose(xy, [0.05, -0.02], atol=0.01)
    assert observe_label_xy(ex, 'cup', np.array([0.0, 0.0])) is None


def test_container_centre_volume_vs_top_band_for_a_leaning_container():
    """A leaning container: its top 2 cm band sits 10 cm behind (-y) its bulk. Default = top band; volume = all points."""
    rng = np.random.default_rng(1)
    bulk = np.column_stack([rng.normal(0, 0.02, 600), rng.normal(0.0, 0.02, 600), rng.uniform(1.00, 1.10, 600)])
    top = np.column_stack([rng.normal(0, 0.02, 100), rng.normal(-0.10, 0.02, 100), rng.uniform(1.18, 1.20, 100)])
    pts = np.vstack([bulk, top])
    det = N(mask=np.ones((2, 2)), position_3d=np.array([0.0, -0.01, 1.1]))
    c_top, _, _ = _container_support(_executor(pts), det)
    c_vol, _, _ = _container_support(_executor(pts, volume=True), det)
    assert abs(c_top[1] - (-0.10)) < 0.02          # top band: displaced by the lean
    assert abs(c_vol[1] - 0.0) < 0.03              # volume median: over the bulk
