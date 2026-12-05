"""Avoidance integration (spec steps 4-7): label propagation to mask-less frames, sphere exclusion of an unmasked
target, the planner prompt note, the replan note, and LiberoExecutor._transit dispatch. The executor tests need the
simulator stack (mujoco, spark_core) and skip without it."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from spark_bench.libero_pro.avoidance import AvoidanceConfig, AvoidanceMapBuilder, CameraFrame, PlanResult
from spark_bench.libero_pro.avoidance import prompt as avoidance_prompt
from spark_bench.tests.test_avoidance_map import (AGENT_MAT, AGENT_POS, BOUNDS_MAX, BOUNDS_MIN, FOVY, OBSTACLE,
                                                  TARGET, WRIST_MAT, WRIST_POS, occupied_near, render)


def _frames(wrist_masks: bool):
    boxes = {'box': OBSTACLE, 'mug': TARGET}
    da, ma = render(AGENT_POS, AGENT_MAT, boxes)
    dw, mw = render(WRIST_POS, WRIST_MAT, boxes)
    return [CameraFrame(da, AGENT_POS, AGENT_MAT, FOVY, masks=ma, name='agentview'),
            CameraFrame(dw, WRIST_POS, WRIST_MAT, FOVY, masks=mw if wrist_masks else {}, name='wrist')]


def _builder(**kw):
    return AvoidanceMapBuilder(AvoidanceConfig(voxel_resolution=(60, 60, 40), mask_dilate_px=1, **kw),
                               bounds_min=BOUNDS_MIN, bounds_max=BOUNDS_MAX)


def test_wrist_points_inherit_agentview_labels():
    """SPARK keeps agentview masks only: without propagation the wrist view of the target stays an obstacle."""
    off = _builder(label_projection_depth=0.0, label_propagation_radius=0.0).fuse(_frames(wrist_masks=False))
    proj = _builder(label_propagation_radius=0.0).fuse(_frames(wrist_masks=False))
    on = _builder().fuse(_frames(wrist_masks=False))
    n_off = occupied_near(off.build(target_labels=['mug']), *TARGET)
    n_proj = occupied_near(proj.build(target_labels=['mug']), *TARGET)
    assert n_off > 0 and n_proj < n_off                       # projection labels the hidden faces
    assert occupied_near(on.build(target_labels=['mug']), *TARGET) == 0
    # the obstacle keeps its own label and stays an obstacle
    assert occupied_near(on.build(target_labels=['mug']), *OBSTACLE) > 0


def test_unmasked_target_removed_as_sphere():
    b = _builder().fuse([CameraFrame(f.depth, f.cam_pos, f.cam_mat, f.fovy, masks={}, name=f.name)
                         for f in _frames(wrist_masks=False)])
    assert not b.has_label('mug')
    centre = 0.5 * (TARGET[0] + TARGET[1])
    assert occupied_near(b.build(), *TARGET) > 0
    assert occupied_near(b.build(exclude_spheres=[(centre, 0.06)]), *TARGET) == 0


def test_prompt_note_only_when_enabled(monkeypatch):
    base = 'SYSTEM PROMPT\n'
    monkeypatch.delenv('SPARK_AVOIDANCE_PROMPT', raising=False)
    assert avoidance_prompt.with_avoidance_note(base) == base
    monkeypatch.setenv('SPARK_AVOIDANCE_PROMPT', '1')
    out = avoidance_prompt.with_avoidance_note(base)
    assert out.startswith('SYSTEM PROMPT') and 'avoid:' in out and 'margin:' in out and 'path:' in out


def test_replan_instruction():
    pytest.importorskip('mujoco')
    pytest.importorskip('spark_core')
    from spark_bench.fair.execution import _replan_instruction
    on, off = SimpleNamespace(avoidance=True), SimpleNamespace(avoidance=False)
    tm = {'scene_aborts': [{'reason': 'no_path', 'detail': 'no_path: goal_blocked', 'label': 'plate'}]}
    assert _replan_instruction('put the bowl on the plate', tm, off) == 'put the bowl on the plate'
    out = _replan_instruction('put the bowl on the plate', tm, on)
    assert out.startswith('put the bowl on the plate') and 'goal_blocked' in out and "'plate'" in out
    tm2 = {'scene_aborts': [{'reason': 'target_missing', 'label': 'plate'}]}
    assert _replan_instruction('x', tm2, on) == 'x'


# ---- LiberoExecutor._transit -----------------------------------------------------------------------------------
class _FakeAvoid:
    def __init__(self, result):
        self.result, self.calls = result, []

    def plan(self, target, label, params):
        self.calls.append((np.asarray(target).copy(), label, dict(params)))
        return self.result


def _fake_executor(avoidance=True, on_fail='recover', result=None):
    pytest.importorskip('mujoco')
    pytest.importorskip('spark_core')
    from spark_bench.libero_pro.executor import LiberoExecutor
    moves = []
    ex = SimpleNamespace(cfg=SimpleNamespace(avoidance=avoidance, avoidance_on_fail=on_fail,
                                             avoidance_waypoint_steps=60),
                         _avoid=_FakeAvoid(result), _cur_params={'keypoint_label': 'plate'}, trial_meta={},
                         abort=None, moves=moves)
    ex._move_to = lambda t, g, steps=200, **kw: moves.append(('move', np.round(t, 3).tolist(), steps, kw)) or 0.0
    ex._move_to_monitored = lambda lbl, t, g, steps=200: moves.append(('mon', np.round(t, 3).tolist(), steps, lbl)) or 0.0
    ex._transit = LiberoExecutor._transit.__get__(ex)
    return ex


def test_transit_off_is_the_original_move():
    ex = _fake_executor(avoidance=False)
    ex._transit(np.array([0.1, 0.2, 1.1]), False, steps=600, label='plate', monitored=True)
    assert ex.moves == [('mon', [0.1, 0.2, 1.1], 600, 'plate')] and ex._avoid.calls == []
    ex.moves.clear()
    ex._transit(np.array([0.1, 0.2, 1.1]), True, steps=150, label='bowl', tol=0.02)
    assert ex.moves == [('move', [0.1, 0.2, 1.1], 150, {'tol': 0.02})]


def test_transit_direct_when_slot_says_so():
    ex = _fake_executor(result=None)   # AvoidanceContext.plan returns None for path: direct / avoid: none / no map
    ex._transit(np.array([0.1, 0.2, 1.1]), False, steps=600, label='plate', monitored=True)
    assert ex.moves == [('mon', [0.1, 0.2, 1.1], 600, 'plate')]


def test_transit_tracks_waypoints_then_original_final_move():
    tgt = np.array([0.1, 0.2, 1.1])
    wps = np.array([[0.0, 0.0, 1.15], [0.05, 0.1, 1.15], tgt])
    ex = _fake_executor(result=PlanResult(True, wps, goal=tgt, pre_goal=tgt))
    ex._transit(tgt, False, steps=600, label='plate', monitored=True)
    assert [m[0] for m in ex.moves] == ['move', 'move', 'mon']
    assert ex.moves[0][2] == 60 and ex.moves[0][3] == {'tol': 0.015}
    assert ex.moves[-1] == ('mon', [0.1, 0.2, 1.1], 600, 'plate')
    assert ex._avoid.calls[0][1] == 'plate' and ex._avoid.calls[0][2]['keypoint_label'] == 'plate'


def test_transit_no_path_aborts_to_recovery():
    ex = _fake_executor(result=PlanResult(False, np.empty((0, 3)), reason='no_path: goal_blocked'))
    from spark_bench.libero_pro.executor import TransitAborted
    with pytest.raises(TransitAborted):
        ex._transit(np.array([0.1, 0.2, 1.1]), False, steps=600, label='plate')
    assert ex.moves == []
    assert ex.abort['reason'] == 'no_path' and ex.abort['detail'] == 'no_path: goal_blocked'
    assert ex.trial_meta['scene_abort'] is ex.abort


def test_transit_no_path_direct_fallback():
    ex = _fake_executor(on_fail='direct', result=PlanResult(False, np.empty((0, 3)), reason='no_path: disconnected'))
    ex._transit(np.array([0.1, 0.2, 1.1]), False, steps=500, label='plate')
    assert ex.moves == [('move', [0.1, 0.2, 1.1], 500, {})] and ex.abort is None


def test_transit_goal_outside_map_moves_directly():
    """A hover point above the mapped box (wine rack) is no reason to abort: the map knows nothing there."""
    ex = _fake_executor(result=PlanResult(False, np.empty((0, 3)), reason='no_path: goal_outside_workspace'))
    ex._transit(np.array([0.1, 0.2, 1.6]), False, steps=600, label='wine rack', monitored=True)
    assert ex.moves == [('mon', [0.1, 0.2, 1.6], 600, 'wine rack')] and ex.abort is None


def test_primitive_transit_helper_without_executor_transit():
    """Executors without _transit (test doubles) keep the original straight move."""
    pytest.importorskip('mujoco')
    pytest.importorskip('spark_core')
    from spark_bench.libero_pro.primitives._common import transit
    moves = []
    ex = SimpleNamespace(_move_to=lambda t, g, steps=200, **kw: moves.append(('move', steps, kw)),
                         _move_to_monitored=lambda lbl, t, g, steps=200: moves.append(('mon', steps, lbl)))
    transit(ex, np.zeros(3), True, steps=150, label='bowl', tol=0.02)
    transit(ex, np.zeros(3), False, steps=600, label='plate', monitored=True)
    assert moves == [('move', 150, {'tol': 0.02}), ('mon', 600, 'plate')]


def test_held_radius_ignores_dilation_and_projected_points():
    """The dilated mask and the projected wrist labels reach table points behind the object; the held-object
    radius uses the undilated agentview mask above the table."""
    from spark_bench.libero_pro.avoidance.map_builder import estimate_held_radius
    from spark_bench.tests.test_avoidance_map import TABLE_Z
    b = AvoidanceMapBuilder(AvoidanceConfig(voxel_resolution=(60, 60, 40), mask_dilate_px=4),
                            bounds_min=BOUNDS_MIN, bounds_max=BOUNDS_MAX, table_z=TABLE_Z).fuse(_frames(False))
    lo, hi = np.asarray(TARGET[0]), np.asarray(TARGET[1])
    true_r = 0.5 * np.hypot(*(hi - lo)[:2])
    r_obj = estimate_held_radius(b.object_points('mug'))
    r_all = estimate_held_radius(b.label_points('mug'))
    assert abs(r_obj - true_r) < 0.01 and r_obj < r_all
