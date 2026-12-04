"""python test_eval_taxonomy.py (no simulator needed)."""
from eval_taxonomy import EpisodeTimeout, NonFiniteState, ReplayCacheMiss, SimTimeLimit, classify_exception, episode_outcome, score_contacts


def raised(fn):
    try:
        fn()
    except BaseException as error:
        return error


def test_generated_code_errors():
    assert classify_exception(raised(lambda: exec('x = (', {})))[0] == 'llm_error'
    assert classify_exception(raised(lambda: exec('undefined_name()', {})))[0] == 'llm_error'
    error = AssertionError('Unknown object name: blue cup')
    assert classify_exception(error)[0] == 'llm_error'


def test_respondable_only_collision():
    gripper = {'Panda_gripper', 'Panda_leftfinger_respondable'}
    respondable = {'lampshade': False, 'grill': True, 'box': True, 'rubbish': True}
    # non-respondable mesh only: diagnostic, not a collision (decisions.md 19)
    s = score_contacts([('Panda_link5_respondable', 'lampshade')], gripper, respondable, set())
    assert not s['collision'] and s['nonphysical_arm_link_contacts'] == [('Panda_link5_respondable', 'lampshade')]
    assert s['physical_arm_link_contacts'] == []
    s = score_contacts([('Panda_link5_respondable', 'lampshade'), ('Panda_link6_respondable', 'grill')], gripper, respondable, set())
    assert s['collision'] and s['physical_arm_link_contacts'] == [('Panda_link6_respondable', 'grill')]
    # gripper on a task object is expected; on an evaluator obstacle it is a collision
    assert not score_contacts([('Panda_gripper', 'rubbish')], gripper, respondable, {'box'})['collision']
    assert score_contacts([('Panda_leftfinger_respondable', 'box')], gripper, respondable, {'box'})['collision']
    # a scene shape without a flag is a bug in the caller, not silently physical or not
    try:
        score_contacts([('Panda_link1_respondable', 'unknown')], gripper, respondable, set())
    except KeyError:
        pass
    else:
        raise AssertionError('unknown shape must raise')


def test_perception_error():
    # known object, zero visible mask pixels (envs/rlbench_env.py get_3d_obs_by_name)
    error = ValueError('Object saucepan_lid not found in the scene')
    assert classify_exception(error)[0] == 'perception_error'


def test_motion_and_unclassified():
    # numpy C call from generated code: innermost Python frame is the generated code
    error = raised(lambda: exec('import numpy as np\nnp.zeros(3).reshape(2)', {}))
    assert classify_exception(error)[0] == 'llm_error'
    # raised inside VoxPoser code (maps/planner): could be an LLM misuse or a VoxPoser bug -> not guessed
    code = compile('raise IndexError("voxel")', '/x/voxposer_src/interfaces.py', 'exec')
    assert classify_exception(raised(lambda: exec(code, {})))[0] == 'unclassified_error'
    code = compile('raise RuntimeError("path")', '/x/site-packages/rlbench/action_modes/arm_action_modes.py', 'exec')
    assert classify_exception(raised(lambda: exec(code, {})))[0] == 'motion_error'


def test_timeout_not_caught_by_generated_code():
    def program():
        try:
            raise EpisodeTimeout()
        except Exception:
            raise AssertionError('generated-code style except Exception must not catch the timeout')
    error = raised(program)
    assert classify_exception(error) == ('infra_error', 'wall-clock backstop')


def test_sim_limit_and_state_errors_not_caught():
    for cls, expected in [(SimTimeLimit, ('timeout', 'sim-time limit')),
                          (NonFiniteState, ('motion_error', 'non-finite simulator state')),
                          (ReplayCacheMiss, ('infra_error', 'replay cache miss'))]:
        def program():
            try:
                raise cls()
            except Exception:  # upstream VoxPoser's failed-arm-action catch and generated code
                raise AssertionError('except Exception must not catch it')
        assert classify_exception(raised(program)) == expected


def test_outcome_precedence():
    assert episode_outcome(False, None, None, False, 0) == 'setup_error'
    assert episode_outcome(True, 'timeout', False, False, 3) == 'infra_error'
    assert episode_outcome(True, 'timeout', True, False, 0) == 'timeout'
    assert episode_outcome(True, 'motion_error', True, True, 0) == 'motion_error'
    assert episode_outcome(True, None, True, True, 0) == 'collision'
    assert episode_outcome(True, None, True, False, 0) == 'success'
    assert episode_outcome(True, None, False, False, 0) == 'task_failure'


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
    print('PASS')
