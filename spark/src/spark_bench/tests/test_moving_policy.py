from types import SimpleNamespace

import numpy as np
import pytest

from spark_bench.libero_pro import moving_policy as policy
from spark_bench.libero_pro.primitives.keypoint import _interrupt_transfer


def images(dx: int, dy: int):
    rng = np.random.default_rng(720)
    background = rng.integers(50, 90, size=(90, 128, 3), dtype=np.uint8)
    before = background.copy()
    bbox = (slice(28, 45), slice(37, 59))
    before[bbox] = rng.integers(20, 240, size=(17, 22, 3), dtype=np.uint8)
    mask = np.zeros(before.shape[:2], bool)
    mask[bbox] = True
    after = background.copy()
    after[28+dy:45+dy, 37+dx:59+dx] = before[bbox]
    return before, after, mask


@pytest.mark.parametrize('step', [(27, 9), (-18, -14), (0, 0)])
def test_track_target_both_directions_and_unchanged(step):
    before, after, mask = images(*step)
    pixel = policy.reference_pixel(mask, np.ones(mask.shape))
    result, _ = policy.track_pixel(before, after, mask, pixel)
    assert result == pytest.approx(np.asarray(pixel) + step, abs=.1)


def test_track_abstains_on_identical_distractor():
    before, after, mask = images(27, 9)
    after[28:45, 4:26] = before[28:45, 37:59]
    result, _ = policy.track_pixel(before, after, mask, (48, 36))
    assert result is None


def test_horizontal_translation_uses_depth_and_camera_extrinsic():
    depth = np.full((60, 80), .6)
    top_down = SimpleNamespace(mat=np.eye(3), fovy=90.)
    shift = policy.horizontal_shift((25, 25), (30, 29), depth, top_down)
    assert shift == pytest.approx([.10, -.08, 0])
    assert policy.horizontal_shift((25, 25), (-2, 6), depth, top_down) is None


def test_event_only_occurs_once_and_planner_does_not_receive_injected_delta(monkeypatch):
    before, after, mask = images(4, 3)
    depth = np.ones(mask.shape) * .6
    frames = iter([(before, depth), (after, depth)])
    monkeypatch.setattr(policy, '_camera', lambda ex: next(frames))
    monkeypatch.setattr(policy, 'get_camera_params', lambda env: SimpleNamespace(mat=np.eye(3), fovy=90.))
    ex = SimpleNamespace(cfg=SimpleNamespace(), env=None, last_pick_label='a', instruction='put a on b',
                         det_map={'b': SimpleNamespace(mask=mask, position_3d=np.ones(3))},
                         last_place_target=np.zeros(3))
    record = {}
    injections = []
    # Even a truth-bearing test callback's return value must have no effect on control.
    def move():
        injections.append(True)
        return np.array([9.,9.,9.])
    ex.cfg._moving_event = lambda executor, label, target: policy.interrupt_destination(
        executor, label, target, arm='track', perturb=move, record=record)
    shifted = _interrupt_transfer(ex, 'b', np.zeros(3))
    assert shifted == pytest.approx([4*.6/45, -3*.6/45, 0.])
    assert _interrupt_transfer(ex, 'b', shifted) == pytest.approx(shifted)
    assert len(injections) == 1
    del ex.cfg._moving_event
    nominal = np.ones(3)
    assert _interrupt_transfer(ex, 'b', nominal) is nominal
