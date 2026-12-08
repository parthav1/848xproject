from types import SimpleNamespace

import numpy as np
import pytest

from spark_bench.libero_pro import stationary_gate


@pytest.mark.parametrize(('delta','choice'),[(None,'native'),([.01,0,0],'stale'),([.015,0,0],'stale'),([.08,0,0],'native')])
def test_gate_uses_frozen_estimate_and_preserves_waypoint(monkeypatch, delta, choice):
    target = np.array([.2, .1, .4])
    executor = SimpleNamespace(cfg=SimpleNamespace(scene_diff_moved_cm=1.5, scene_diff=False),
                               last_place_target=target.copy())
    def tracker(shadow,label,waypoint,*,arm,perturb,record):
        assert shadow is not executor and arm == 'track'
        perturb()
        record['interrupted'] = True
        if delta is not None:
            shadow.last_place_target = waypoint + delta
            record['estimated_delta_m'] = delta
    monkeypatch.setattr(stationary_gate,'interrupt_destination',tracker)
    calls, rec = [], {}
    actual = stationary_gate.gated_interrupt(executor,'arbitrary destination',target,arm='gated',
                                              perturb=lambda:calls.append(True),record=rec)
    assert calls == [True]
    assert rec['selected_behavior'] == choice
    assert executor.cfg.scene_diff == (choice == 'native')
    np.testing.assert_array_equal(actual,target)
    np.testing.assert_array_equal(executor.last_place_target,target)
