from types import SimpleNamespace

import numpy as np
import pytest

from interruption import install_resume_monitor


@pytest.mark.parametrize("displacement,refresh,expected", [
    (4, True, [1, 5, 5]), (4, False, [1, 1]), (0, True, [1, 1])
])
def test_only_active_plan_restarts_when_target_moves(displacement, refresh, expected):
    target = 1
    sent = []
    events = []
    env = SimpleNamespace(workspace_bounds_min=np.zeros(3), workspace_bounds_max=np.ones(3),
                          apply_action=sent.append, get_ee_pos=lambda: np.zeros(3))
    original = env.apply_action

    def execute(obs, get_map):
        waypoint = int(np.where(get_map())[0][0])
        for _ in range(2):
            env.apply_action(waypoint)

    def affordance():
        result = np.zeros((11, 11, 11))
        result[target, 1, 1] = 1
        return result

    def poll():
        nonlocal target
        if len(sent) == 1:
            target += displacement
            return True
        return False

    shared = {"execute": execute}
    lmps = {"composer_ui": SimpleNamespace(_variable_vars=shared)}
    install_resume_monitor(lmps, SimpleNamespace(_map_size=11), env, poll, refresh, events)
    shared["execute"](lambda: {}, affordance)
    assert sent == expected
    assert env.apply_action is original
    assert events[0]["map_shift_m"] == pytest.approx(displacement / 10)
