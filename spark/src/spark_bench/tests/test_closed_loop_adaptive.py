"""Sprint 12 CP2 mandatory integration tests: end-to-end BT control flow + SPARK adaptive verify."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from spark_bench.fair.execution import _attempt_ok
from spark_bench.libero_pro import conditions as C
from spark_bench.libero_pro.perception import adaptive_verify as av
from spark_bench.libero_pro.perception.detect import CameraParams, DetectionResult
from spark_core.sam3 import ObjectDetection


class _SimClockEnv:
    """Minimal sim env stub with monotonic timestep, step budget, and controllable check_success."""

    def __init__(self, check_success_fn=None):
        self.timestep = 100
        self.env = self  # sim_step reads getattr(env, 'env', env).timestep
        self._check_fn = check_success_fn or (lambda: False)
        self.step_calls = 0

    def step(self, action):
        self.step_calls += 1
        self.timestep += 1
        return {}, 0.0, False, {}

    def check_success(self):
        return self._check_fn()


class _FakeBTExecutor(C.TreeMixin):
    """Real TreeMixin walker recording executed nodes, recovery attempts, and step timestamps."""

    def __init__(self, env: _SimClockEnv, cfg, instruction: str = 'Put the plate on the stove'):
        self.env = env
        self.cfg = cfg
        self.instruction = instruction
        self.prompts_for_refresh = ['plate', 'stove']
        self.sam3 = object()  # non-None; redetect_agentview/wrist supplied by test harness
        self.det_map = {}
        self.depth = None
        self.cam_pos = None
        self.cam_mat = None
        self.cam_fovy = 45.0
        self.cam_w = 128
        self.cam_h = 128
        self.last_pick_label = 'plate'
        self._aperture_at_release = 0.04
        self._aperture_now = 0.079
        self.holding = True
        self.abort = None
        self.pick_failed = None
        self.trial_meta = {}
        self._pre_place_snapshot = None
        self.executed = []
        self.recovery_actions = []

    def _goal_satisfied(self):
        # Under SPARK_NO_ORACLE=1 this must never consult env.check_success()
        import os
        if os.environ.get('SPARK_NO_ORACLE', '').strip() in ('1', 'true', 'yes'):
            return False
        return bool(self.env.check_success())

    def _ee(self):
        return np.array([0.0, 0.0, 0.85], dtype=float)

    def _move_to(self, *args, **kwargs):
        self.recovery_actions.append(('lift_for_retry', self.env.timestep))
        self.env.step(np.zeros(7))

    def dispatch_action(self, idx, node):
        t = node.get('type')
        self.executed.append({'idx': idx, 'type': t, 'step': self.env.timestep})
        if t in ('grasp_recovery', 'place_recovery'):
            self.recovery_actions.append((t, self.env.timestep))
        if t == 'release':
            self.holding = False
        self.env.step(np.zeros(7))
        return True


def _make_topdown_det(label: str, mask: np.ndarray, depth: np.ndarray, conf: float = 0.90) -> ObjectDetection:
    cam_pos = np.array([0.0, 0.0, 1.50], dtype=np.float64)
    cam_mat = np.eye(3, dtype=np.float64)
    fovy = 45.0
    h, w = depth.shape
    ys, xs = np.where(mask > 0)
    f = float(h) / (2.0 * np.tan(np.deg2rad(fovy) / 2.0))
    dvals = depth[ys, xs]
    valid = np.isfinite(dvals) & (dvals > 0.01) & (dvals < 10.0)
    if np.any(valid):
        vx, vy, vd = xs[valid].astype(float), ys[valid].astype(float), dvals[valid].astype(float)
        pts = np.stack([(vx - w / 2.0) * vd / f, -(vy - h / 2.0) * vd / f, -vd], axis=1) + cam_pos
        pos3d = np.median(pts, axis=0)
        mean_d = float(np.mean(vd))
    else:
        pos3d = np.array([0.0, 0.0, 0.80], dtype=float)
        mean_d = 0.0
    return ObjectDetection(
        label=label,
        confidence=conf,
        centroid_2d=(float(np.mean(xs)) if len(xs) else 0.0, float(np.mean(ys)) if len(ys) else 0.0),
        mask_area=int(np.sum(mask > 0)),
        depth_meters=mean_d,
        position_3d=pos3d,
        bbox=(int(np.min(xs)) if len(xs) else 0, int(np.min(ys)) if len(ys) else 0,
              int(np.max(xs)) if len(xs) else 0, int(np.max(ys)) if len(ys) else 0),
        mask=mask,
    )


def _render_scene(obj_z: float | None, surf_z: float = 0.80, bad_depth: bool = False):
    h = w = 128
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    depth = np.full((h, w), 1.50 - surf_z, dtype=np.float32)  # surface plane at z=0.80
    tgt_mask = np.zeros((h, w), dtype=np.uint8)
    tgt_mask[20:108, 20:108] = 1
    dets = [_make_topdown_det('stove', tgt_mask, depth, conf=0.92)]

    if obj_z is not None:
        obj_mask = np.zeros((h, w), dtype=np.uint8)
        obj_mask[52:76, 52:76] = 1
        depth[obj_mask > 0] = 1.50 - obj_z
        # Un-occlude target under object slightly or leave perimeter (tgt_mask keeps perimeter)
        tgt_mask[obj_mask > 0] = 0
        dets[0] = _make_topdown_det('stove', tgt_mask, depth, conf=0.92)
        dets.append(_make_topdown_det('plate', obj_mask, depth, conf=0.90))

    if bad_depth:
        depth[:] = np.nan

    cam = CameraParams(pos=np.array([0.0, 0.0, 1.50]), mat=np.eye(3), fovy=45.0)
    return DetectionResult(rgb=rgb, depth=depth, wrist_rgb=None, cam=cam,
                           det_map={d.label: d for d in dets}, dets=dets)


def _bt_score():
    return {
        'tree': {
            'type': 'sequence',
            'children': [
                {
                    'type': 'fallback',
                    'children': [
                        {
                            'type': 'sequence',
                            'children': [
                                {'type': 'move_to_place', 'params': {'keypoint_label': 'stove'}},
                                {'type': 'release', 'params': {}},
                                {'type': 'verify_placed', 'params': {'obj': 'plate', 'container': 'stove', 'relation': 'on'}},
                            ],
                        },
                        {
                            'type': 'sequence',
                            'children': [
                                {'type': 'grasp_recovery', 'params': {}},
                                {'type': 'place_recovery', 'params': {}},
                            ],
                        },
                    ],
                },
                {'type': 'wait', 'params': {}},
            ],
        }
    }


def _install_mock_perception(monkeypatch, ag_frames: list[DetectionResult], vlm_responses: list[tuple[str, str]] | None = None):
    ag_q = list(ag_frames)
    vlm_q = list(vlm_responses or [('UNKNOWN', 'default')])
    vlm_calls = []

    def fake_ag(env, sam3, prompts, cfg, **kw):
        env.step(np.zeros(7))
        return ag_q.pop(0) if len(ag_q) > 1 else ag_q[0]

    def fake_wr(env, sam3, prompts, cfg, **kw):
        env.step(np.zeros(7))
        return None  # agentview provides clean top-down mask+depth in synthetic integration tests

    class FakeVLM:
        def generate(self, contents, **kw):
            v, r = vlm_q.pop(0) if len(vlm_q) > 1 else vlm_q[0]
            vlm_calls.append((v, r))
            return json.dumps({'verdict': v, 'reason': r})

    monkeypatch.setattr(av, 'redetect_agentview', fake_ag)
    monkeypatch.setattr(av, 'redetect_wrist', fake_wr)
    monkeypatch.setattr(av, '_get_vlm_client', lambda: FakeVLM())
    monkeypatch.setattr(C, 'aperture', lambda ex: ex._aperture_now)
    monkeypatch.setattr(C, 'simulator_truth', lambda ex: {'mock_truth': True})
    return vlm_calls


def _save_trace(name: str, ex: _FakeBTExecutor, attempt_ok: bool):
    out_dir = Path('results/sprint12_integration_tests')
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        'test': name,
        'executed_actions': ex.executed,
        'recovery_actions': ex.recovery_actions,
        'pc_events': ex.trial_meta.get('pc_events', []),
        'tree_runs': ex.trial_meta.get('tree_runs', []),
        'tree_ok': ex.trial_meta.get('tree_ok'),
        'attempt_ok': attempt_ok,
        'verify_vlm_calls': ex.trial_meta.get('verify_vlm_calls', 0),
        'final_sim_step': ex.env.timestep,
    }
    (out_dir / f'{name}.json').write_text(json.dumps(rec, indent=2))


def _cfg(unknown_policy='pass_abstain'):
    return SimpleNamespace(
        verify_placed_mode='adaptive',
        verify_settle_steps=3,
        verify_reobs_steps=3,
        verify_unknown_policy=unknown_policy,
        cam_width=128,
        cam_height=128,
        verbose=False,
    )


def test_cp2_1_correct_placement_continues(monkeypatch):
    monkeypatch.setenv('SPARK_NO_ORACLE', '1')
    monkeypatch.delenv('SPARK_ORACLE_RETRY', raising=False)
    env = _SimClockEnv()
    ex = _FakeBTExecutor(env, _cfg())
    # Provide pre_place unoccluded slab so perimeter occlusion beneath plate resolves cleanly
    full_slab = _render_scene(obj_z=None, surf_z=0.80)
    # Use full_slab as init prior det_map entry
    ex.det_map = {'stove': full_slab.dets[0]}
    ex.depth = full_slab.depth
    ex.cam_pos, ex.cam_mat, ex.cam_fovy = full_slab.cam.pos, full_slab.cam.mat, full_slab.cam.fovy
    ex.sam3 = SimpleNamespace(_backproject_mask=lambda mask, d, p, m, fovy, w, h: np.stack(
        [np.zeros(int(np.sum(mask > 0))), np.zeros(int(np.sum(mask > 0))), np.full(int(np.sum(mask > 0)), 0.80)], axis=1
    ))
    from spark_core import sim_detect
    ex.sam3._backproject_mask = sim_detect.backproject_mask

    frame_ok = _render_scene(obj_z=0.806, surf_z=0.80)  # resting 6 mm above stove
    vlm_calls = _install_mock_perception(monkeypatch, [frame_ok])

    ex._run_tree(_bt_score())
    ok = _attempt_ok(env, ex.trial_meta)
    _save_trace('cp2_1_correct_continues', ex, ok)

    evs = ex.trial_meta['pc_events']
    assert len(evs) == 1 and evs[0]['verdict'] == 'VERIFIED' and evs[0]['n_obs'] == 1
    assert [a['type'] for a in ex.executed] == ['move_to_place', 'release', 'wait']
    assert ex.recovery_actions == []
    assert len(vlm_calls) == 0
    assert ex.trial_meta['tree_runs'][0]['reattempts'] == 0 and ok is True


def test_cp2_2_incorrect_placement_confirmed_triggers_recovery(monkeypatch):
    monkeypatch.setenv('SPARK_NO_ORACLE', '1')
    monkeypatch.delenv('SPARK_ORACLE_RETRY', raising=False)
    env = _SimClockEnv()
    ex = _FakeBTExecutor(env, _cfg())
    full_slab = _render_scene(obj_z=None, surf_z=0.80)
    ex.det_map = {'stove': full_slab.dets[0]}
    ex.depth = full_slab.depth
    ex.cam_pos, ex.cam_mat, ex.cam_fovy = full_slab.cam.pos, full_slab.cam.mat, full_slab.cam.fovy
    from spark_core import sim_detect
    ex.sam3 = SimpleNamespace(_backproject_mask=sim_detect.backproject_mask)

    frame_float = _render_scene(obj_z=0.86, surf_z=0.80)  # floating +6 cm on both obs
    vlm_calls = _install_mock_perception(monkeypatch, [frame_float, frame_float])

    ex._run_tree(_bt_score())
    ok = _attempt_ok(env, ex.trial_meta)
    _save_trace('cp2_2_confirmed_violation_recovery', ex, ok)

    evs = ex.trial_meta['pc_events']
    assert len(evs) == 1 and evs[0]['verdict'] == 'VIOLATED' and evs[0]['confirmed'] is True and evs[0]['n_obs'] == 2
    assert 'grasp_recovery' in [a['type'] for a in ex.executed]
    assert 'place_recovery' in [a['type'] for a in ex.executed]
    assert ex.trial_meta['tree_runs'][0]['reattempts'] == 1
    assert len(vlm_calls) == 0 and ok is True  # fallback recovery branch succeeded in BT


def test_cp2_3_missing_detection_reobserves_not_destructive_recovery(monkeypatch):
    monkeypatch.setenv('SPARK_NO_ORACLE', '1')
    monkeypatch.delenv('SPARK_ORACLE_RETRY', raising=False)
    env = _SimClockEnv()
    ex = _FakeBTExecutor(env, _cfg())
    full_slab = _render_scene(obj_z=None, surf_z=0.80)
    ex.det_map = {'stove': full_slab.dets[0]}
    ex.depth = full_slab.depth
    ex.cam_pos, ex.cam_mat, ex.cam_fovy = full_slab.cam.pos, full_slab.cam.mat, full_slab.cam.fovy
    from spark_core import sim_detect
    ex.sam3 = SimpleNamespace(_backproject_mask=sim_detect.backproject_mask)

    frame_missing = _render_scene(obj_z=None, surf_z=0.80)   # obs1: object missing -> UNKNOWN
    frame_found = _render_scene(obj_z=0.805, surf_z=0.80)    # obs2: object seen resting -> VERIFIED
    vlm_calls = _install_mock_perception(monkeypatch, [frame_missing, frame_found])

    ex._run_tree(_bt_score())
    ok = _attempt_ok(env, ex.trial_meta)
    _save_trace('cp2_3_missing_detection_reobserve', ex, ok)

    evs = ex.trial_meta['pc_events']
    assert evs[0]['verdict'] == 'VERIFIED' and evs[0]['n_obs'] == 2 and evs[0]['resolved_unknown'] is True
    assert evs[0]['obs_trace'][0]['verdict'] == 'UNKNOWN'
    assert evs[0]['obs_trace'][1]['verdict'] == 'VERIFIED'
    assert ex.recovery_actions == []
    assert [a['type'] for a in ex.executed] == ['move_to_place', 'release', 'wait']
    assert len(vlm_calls) == 0 and ok is True


def test_cp2_4_moving_or_settling_object_bounded_reobservation(monkeypatch):
    monkeypatch.setenv('SPARK_NO_ORACLE', '1')
    monkeypatch.delenv('SPARK_ORACLE_RETRY', raising=False)
    env = _SimClockEnv()
    ex = _FakeBTExecutor(env, _cfg())
    full_slab = _render_scene(obj_z=None, surf_z=0.80)
    ex.det_map = {'stove': full_slab.dets[0]}
    ex.depth = full_slab.depth
    ex.cam_pos, ex.cam_mat, ex.cam_fovy = full_slab.cam.pos, full_slab.cam.mat, full_slab.cam.fovy
    from spark_core import sim_detect
    ex.sam3 = SimpleNamespace(_backproject_mask=sim_detect.backproject_mask)

    frame_dropping = _render_scene(obj_z=0.835, surf_z=0.80)  # obs1: still falling (+3.5 cm -> VIOLATED)
    frame_landed = _render_scene(obj_z=0.805, surf_z=0.80)    # obs2: settled (+0.5 cm -> VERIFIED)
    vlm_calls = _install_mock_perception(monkeypatch, [frame_dropping, frame_landed])

    ex._run_tree(_bt_score())
    ok = _attempt_ok(env, ex.trial_meta)
    _save_trace('cp2_4_settling_object_reobserve', ex, ok)

    evs = ex.trial_meta['pc_events']
    assert evs[0]['verdict'] == 'VERIFIED' and evs[0]['n_obs'] == 2 and evs[0]['settled_resolved'] is True
    assert evs[0]['obs_trace'][0]['verdict'] == 'VIOLATED'
    assert evs[0]['obs_trace'][1]['verdict'] == 'VERIFIED'
    assert evs[0]['obs_trace'][1]['step'] > evs[0]['obs_trace'][0]['step']
    assert ex.recovery_actions == [] and len(vlm_calls) == 0 and ok is True


def test_cp2_5_persistent_uncertainty_bounded_termination(monkeypatch):
    monkeypatch.setenv('SPARK_NO_ORACLE', '1')
    monkeypatch.delenv('SPARK_ORACLE_RETRY', raising=False)
    env = _SimClockEnv()
    ex = _FakeBTExecutor(env, _cfg(unknown_policy='pass_abstain'))
    full_slab = _render_scene(obj_z=None, surf_z=0.80)
    ex.det_map = {'stove': full_slab.dets[0]}
    ex.depth = full_slab.depth
    ex.cam_pos, ex.cam_mat, ex.cam_fovy = full_slab.cam.pos, full_slab.cam.mat, full_slab.cam.fovy
    from spark_core import sim_detect
    ex.sam3 = SimpleNamespace(_backproject_mask=sim_detect.backproject_mask)

    frame_bad = _render_scene(obj_z=0.805, surf_z=0.80, bad_depth=True)
    vlm_calls = _install_mock_perception(monkeypatch, [frame_bad, frame_bad], [('UNKNOWN', 'severely occluded')])

    ex._run_tree(_bt_score())
    ok = _attempt_ok(env, ex.trial_meta)
    _save_trace('cp2_5_persistent_uncertainty_bounded', ex, ok)

    evs = ex.trial_meta['pc_events']
    assert evs[0]['verdict'] == 'UNKNOWN'
    assert evs[0]['status'] == 'abstain'
    assert evs[0]['unresolved_uncertainty'] is True
    assert evs[0]['n_obs'] == 2
    assert evs[0]['vlm_used'] is True
    assert len(vlm_calls) == 1
    assert ex.recovery_actions == []
    assert [a['type'] for a in ex.executed] == ['move_to_place', 'release', 'wait'] and ok is True


def test_cp2_6_oracle_access_prohibition(monkeypatch):
    monkeypatch.setenv('SPARK_NO_ORACLE', '1')
    monkeypatch.delenv('SPARK_ORACLE_RETRY', raising=False)

    oracle_calls = []

    def forbidden_oracle():
        oracle_calls.append(1)
        raise AssertionError('ORACLE_ACCESS_FORBIDDEN')

    # Check BOTH: (a) simulator_truth disabled -> ZERO oracle calls anywhere,
    # and (b) poisoned/inverted oracle does not change BT verdicts, branches, or recovery actions.
    def _run_trial_with_oracle(oracle_fn, obj_z: float):
        env = _SimClockEnv(check_success_fn=oracle_fn)
        ex = _FakeBTExecutor(env, _cfg())
        full_slab = _render_scene(obj_z=None, surf_z=0.80)
        ex.det_map = {'stove': full_slab.dets[0]}
        ex.depth = full_slab.depth
        ex.cam_pos, ex.cam_mat, ex.cam_fovy = full_slab.cam.pos, full_slab.cam.mat, full_slab.cam.fovy
        from spark_core import sim_detect
        ex.sam3 = SimpleNamespace(_backproject_mask=sim_detect.backproject_mask)
        fr = _render_scene(obj_z=obj_z, surf_z=0.80)
        _install_mock_perception(monkeypatch, [fr, fr])
        ex._run_tree(_bt_score())
        ok = _attempt_ok(env, ex.trial_meta)
        return ex, ok

    ex_t, ok_t = _run_trial_with_oracle(forbidden_oracle, obj_z=0.86)
    ex_f, ok_f = _run_trial_with_oracle(lambda: True, obj_z=0.86)  # Oracle says True on floating failure!
    _save_trace('cp2_6_oracle_prohibited', ex_t, ok_t)

    # Even when oracle raises or falsely claims True, confirmed floating violation triggers recovery
    assert len(oracle_calls) == 0  # simulator_truth mocked for analysis only; runtime NEVER reads check_success
    assert ex_t.trial_meta['pc_events'][0]['verdict'] == 'VIOLATED'
    assert ex_f.trial_meta['pc_events'][0]['verdict'] == 'VIOLATED'
    assert [a['type'] for a in ex_t.executed] == [a['type'] for a in ex_f.executed]
    assert 'grasp_recovery' in [a['type'] for a in ex_t.executed]
    assert ok_t == ok_f
