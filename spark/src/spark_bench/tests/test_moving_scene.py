import numpy as np
import pytest

from spark_bench.libero_pro.moving_scene import candidate_shifts, goal_pair


def test_sweep_candidates_are_seeded_bounded_and_all_directions_present():
    a = candidate_shifts(43)
    np.testing.assert_array_equal(a, candidate_shifts(43))
    assert not np.array_equal(a, candidate_shifts(44))
    radii = np.linalg.norm(a, axis=1)
    assert np.all((radii >= .08) & (radii <= .10))
    assert np.linalg.norm(a.sum(axis=0)) < 1e-10
    assert len(np.unique(a, axis=0)) == 16


def test_single_goal_region_attached_to_movable_recipient():
    p = dict(goal_state=[['in','mug_2','tray_1_inside']], objects={'mug':['mug_2'],'tray':['tray_1']},
             regions={'tray_1_inside': {'target':'tray_1'}})
    assert goal_pair(p) == ('mug_2','tray_1')
    p['goal_state'] = [['on', 'mug_2', 'tray_1']]
    assert goal_pair(p) == ('mug_2','tray_1')
    p['goal_state'] = [['on', 'mug_2', 'table_front']]
    p['regions']['table_front'] = {'target':'table'}
    with pytest.raises(ValueError, match='movable'):
        goal_pair(p)
