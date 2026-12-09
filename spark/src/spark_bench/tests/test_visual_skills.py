import sys
from types import SimpleNamespace

from spark_bench.libero_pro.visual_skills import execute, route


def test_visual_skills_only_route_selected_instructions():
    assert route('Put the wine bottle in the bowl.', ('bowl',)) == 'bowl'
    assert route('Turn off the stove', ('stove',)) == 'stove'
    assert route('Put the cream cheese on the rack', ('rack',)) == 'rack'
    assert route('Put the plate on the top of the drawer', ('plate_drawer',)) == 'plate_drawer'
    assert route('Put the wine bottle ON the plate', ('bowl', 'rack', 'stove')) is None
    assert route('Put the wine bottle in the bowl', ()) is None
    assert route('Do not turn off the stove', ('stove',)) is None


def test_visual_skill_scores_after_settling_and_hides_transient_success(monkeypatch):
    # A temporary positive signal can occur while an object is still in the gripper.
    observation = {'agentview_image': 10, 'robot0_eef_pos': 20, 'wine_bottle_1_pos': 30}
    state = SimpleNamespace(timestep=11, horizon=2000, _observables={})
    terminal_reads = []

    def sim_step(action):
        state.timestep += 1
        return observation, 1.0, True, {'success': True}

    def check_success():
        terminal_reads.append(state.timestep)
        return False

    env = SimpleNamespace(env=state, step=sim_step, check_success=check_success)

    def run(robot, first, config, instruction, meta):
        assert first == {'agentview_image': 10, 'robot0_eef_pos': 20}
        obs, reward, done, info = robot.step([0] * 7)
        assert (obs, reward, done, info) == (first, 0., False, {})
        assert not terminal_reads

    monkeypatch.setitem(sys.modules, 'spark_bench.libero_pro.specialist_bowl', SimpleNamespace(run=run))
    assert not execute('bowl', env, observation, None, 'put the wine bottle in the bowl', {})
    assert terminal_reads == [52]  # One action followed by 40 settling controls.
    assert env.step is sim_step
