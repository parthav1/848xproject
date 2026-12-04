"""Pre-execution checks and repair loop (verify.py). Plain python: `python test_verify.py`.
Recorded Qwen programs (runs/20261126_e2e_qwen14b_bf16) run through the real LMPs in the box world of
fake_voxposer.py; the pure checks are also tested on hand-written facts."""
import contextlib
import io
import json
import unittest

import fake_voxposer as fv
import numpy as np
import verify
from effect_model import GOALS, goal
from program_trace import ProgramTrace, load_recorded_calls


def traced(episode, task, respond=None):
    asked = fv.recorded_llm(load_recorded_calls(fv.E2E / episode / 'program.log'), respond)
    env = fv.FakeEnv(task)
    env.get_object_names = lambda: list(env.object_names)
    lmps, lmp_env = fv.make_lmps(env)
    trace = ProgramTrace(lmps, lmp_env, env, clock=lambda: 0.0)
    instruction = json.loads((fv.E2E / episode / 'result.json').read_text())['instruction']
    return trace, env, instruction, asked


def box(c, s):
    c, s = np.array(c, float), np.array(s, float)
    return dict(centroid=c.tolist(), aabb_min=(c - s / 2).tolist(), aabb_max=(c + s / 2).tolist(), n_points=125)


def call(movable, targets, target, gripper_end, opened=False):
    return dict(kind='execute', movable=movable, targets=targets, target=target, gripper_end=gripper_end, opened=opened)


def facts(geometry, subtasks, generated=()):
    return dict(objects=list(geometry), geometry=geometry, ee0=[0.0, 0.5, 1.4], ee_default=[0.0, 0.5, 1.4], gripper0=1.0,
                error=None, complete=True, generated=list(generated),
                subtasks=[dict(text=t, dry_run_done=True, calls=c, establishes=[], negates=[], requires=[]) for t, c in subtasks])


class RecordedPrograms(unittest.TestCase):
    def test_lid_release_is_flagged_and_predicted_state_matches_dry_run(self):
        trace, env, instruction, _ = traced('TakeLidOffSaucepan_seed0', 'TakeLidOffSaucepan')
        with contextlib.redirect_stdout(io.StringIO()):
            f = verify.dry_run(trace, env, instruction, [])
        self.assertTrue(f['complete'])
        flags = verify.check(f, GOALS['TakeLidOffSaucepan'])
        self.assertEqual([(x['check'], x['subtask']) for x in flags], [('undo', 3), ('goal', 3)])
        self.assertIn('composer("open gripper") undoes holding(saucepan_lid)', flags[0]['problem'])
        # predicted held set after each sub-task = cumulative establishes / negates of the dry run
        held = set()
        for sub, snap in zip(f['subtasks'], verify.predict(f)):
            held |= {e[1] for e in sub['establishes'] if e[0] == 'holding'}
            held -= {e[1] for e in sub['negates'] if e[0] == 'holding'}
            self.assertEqual(snap['held'], held)
        json.dumps(f)   # facts are JSON

    def test_rubbish_and_slide_programs_pass(self):
        for episode, task in [('PutRubbishInBin_seed0', 'PutRubbishInBin'), ('SlideBlockToTarget_seed0', 'SlideBlockToTarget')]:
            trace, env, instruction, _ = traced(episode, task)
            with contextlib.redirect_stdout(io.StringIO()):
                f = verify.dry_run(trace, env, instruction, [])
            self.assertTrue(f['complete'], episode)
            self.assertEqual(verify.check(f, GOALS[task]), [], episode)

    def test_repair_keeps_prefix_and_sends_structured_message(self):
        queries = []

        def respond(query):
            queries.append(query)
            return '# done'   # no further steps: the program ends holding the lid
        trace, env, instruction, _ = traced('TakeLidOffSaucepan_seed0', 'TakeLidOffSaucepan', respond)
        with contextlib.redirect_stdout(io.StringIO()):
            rounds = verify.run(trace, env, instruction, GOALS['TakeLidOffSaucepan'], 'repair')
        self.assertEqual(len(rounds), 2)
        self.assertEqual(rounds[1]['keep'], ['grasp the saucepan_lid', 'back to default pose', 'move to 10cm above the saucepan'])
        self.assertEqual(rounds[1]['program'], rounds[1]['keep'])
        self.assertEqual(rounds[1]['flags'], [])
        self.assertEqual(len(queries), 1)
        self.assertIn('# Executed so far: nothing', queries[0])
        self.assertIn('# Problem: composer("open gripper") undoes holding(saucepan_lid)', queries[0])
        self.assertIn('# Keep these steps: composer("grasp the saucepan_lid"), composer("back to default pose"), '
                      'composer("move to 10cm above the saucepan")', queries[0])

    def test_second_repair_round_shows_the_previous_answer(self):
        queries = []

        def respond(query):
            queries.append(query)
            return 'composer("open gripper")'   # the repair repeats the release
        trace, env, instruction, _ = traced('TakeLidOffSaucepan_seed0', 'TakeLidOffSaucepan', respond)
        with contextlib.redirect_stdout(io.StringIO()):
            rounds = verify.run(trace, env, instruction, GOALS['TakeLidOffSaucepan'], 'repair')
        self.assertEqual(len(rounds), verify.MAX_ROUNDS + 1)
        self.assertEqual(len(queries), 2)
        self.assertNotIn('previous answer', queries[0])
        self.assertIn('# Your previous answer composer("open gripper") has these problems\n'
                      '# Write only the composer calls that come after the kept steps', queries[1])
        self.assertTrue(rounds[-1]['flags'])   # still flagged: executed as is (repair mode)

    def test_selfrefine_stops_when_unchanged(self):
        queries = []

        def respond(query):
            queries.append(query)
            return '\n'.join(f'composer("{t}")' for t in ['grasp the rubbish', 'back to default pose',
                                                           'move to the top of the bin', 'open gripper'])
        trace, env, instruction, _ = traced('PutRubbishInBin_seed0', 'PutRubbishInBin', respond)
        with contextlib.redirect_stdout(io.StringIO()):
            rounds = verify.run(trace, env, instruction, GOALS['PutRubbishInBin'], 'selfrefine')
        self.assertEqual(len(queries), 1)   # round 1 returns the same program: stop
        self.assertIn('# Your program:', queries[0])
        self.assertIn('# Check this program for mistakes', queries[0])
        self.assertEqual(rounds[-1]['program'], rounds[-2]['program'])


    def test_dry_run_error_is_located_in_its_subtask(self):
        calls = [('planner', 'take lid off the saucepan', 'composer("grasp the lid handle")\ncomposer("back to default pose")'),
                 ('composer', 'grasp the lid handle', "movable = parse_query_obj('gripper')\n"
                  "affordance_map = get_affordance_map('a point at the lid handle')\nexecute(movable, affordance_map=affordance_map)"),
                 ('parse_query_obj', 'gripper', "gripper = detect('gripper')\nret_val = gripper"),
                 ('get_affordance_map', 'a point at the lid handle', "affordance_map = get_empty_affordance_map()\n"
                  "h = parse_query_obj('lid handle')\nx, y, z = h.position\naffordance_map[x, y, z] = 1\nret_val = affordance_map"),
                 ('parse_query_obj', 'lid handle', "lid = detect('saucepan_lid')\nret_val = lid.handle")]
        fv.recorded_llm(calls)
        env = fv.FakeEnv('TakeLidOffSaucepan')
        env.get_object_names = lambda: list(env.object_names)
        lmps, lmp_env = fv.make_lmps(env)
        trace = ProgramTrace(lmps, lmp_env, env, clock=lambda: 0.0)
        with contextlib.redirect_stdout(io.StringIO()):
            f = verify.dry_run(trace, env, 'take lid off the saucepan', [])
        self.assertEqual((f['complete'], f['error']['repr'], f['error']['subtask']), (False, "KeyError('handle')", 0))
        self.assertEqual([s['dry_run_done'] for s in f['subtasks']], [False, False])
        flags = verify.check(f, GOALS['TakeLidOffSaucepan'])
        self.assertEqual([(x['check'], x['subtask']) for x in flags], [('api', 0), ('dry_run', 0)])


    def test_repair_planner_model_is_used_for_requeries_only(self):
        trace, env, instruction, _ = traced('TakeLidOffSaucepan_seed0', 'TakeLidOffSaucepan', lambda q: '# done')
        create, models = fv.openai.ChatCompletion.create, []
        fv.openai.ChatCompletion.create = lambda **kw: (models.append((kw['model'], kw['messages'][-1]['content'][-40:])), create(**kw))[1]
        with contextlib.redirect_stdout(io.StringIO()):
            verify.run(trace, env, instruction, GOALS['TakeLidOffSaucepan'], 'repair', 'Qwen2.5-Coder-32B-Instruct-AWQ')
        big = [q for m, q in models if m == 'Qwen2.5-Coder-32B-Instruct-AWQ']
        self.assertEqual(len(big), 1)
        self.assertTrue(big[0].endswith('come after the kept steps.'))
        self.assertTrue(all(m == 'Qwen2.5-Coder-14B-Instruct' for m, q in models if q not in big))

    def test_edit_channel_drops_the_release(self):
        trace, env, instruction, asked = traced('TakeLidOffSaucepan_seed0', 'TakeLidOffSaucepan')
        with contextlib.redirect_stdout(io.StringIO()):
            rounds = verify.run(trace, env, instruction, GOALS['TakeLidOffSaucepan'], 'edit')
        self.assertEqual(rounds[-1]['program'], ['grasp the saucepan_lid', 'back to default pose', 'move to 10cm above the saucepan'])
        self.assertEqual(rounds[-1]['flags'], [])
        self.assertEqual(len(asked), len(set(asked)))   # every request served from the recording, none new

    def test_subtask_channel_requeries_only_the_flagged_composer_call(self):
        queries = []

        def respond(query):
            queries.append(query)
            return '# the lid stays in the closed gripper'   # composer code without execute()
        trace, env, instruction, _ = traced('TakeLidOffSaucepan_seed0', 'TakeLidOffSaucepan', respond)
        with contextlib.redirect_stdout(io.StringIO()):
            rounds = verify.run(trace, env, instruction, GOALS['TakeLidOffSaucepan'], 'subtask')
        self.assertEqual(queries, ['open gripper\n# Constraint: at the end of the task the saucepan_lid is still held'])
        self.assertEqual(rounds[-1]['program'][:3], ['grasp the saucepan_lid', 'back to default pose', 'move to 10cm above the saucepan'])
        self.assertEqual(rounds[-1]['flags'], [])


class PureChecks(unittest.TestCase):
    def test_edit_candidates(self):
        self.assertEqual(verify.edit_candidates(['a', 'b']), [['b'], ['a'], ['a', 'a', 'b'], ['b', 'a', 'b'], ['a', 'b', 'b'],
                                                              ['a', 'b', 'a']])

    def test_requirement(self):
        self.assertEqual(verify.requirement(dict(check='goal', literal='not over(chicken, grill)')),
                         'at the end of the task the chicken is not over the grill')
        self.assertEqual(verify.requirement(dict(check='goal', literal='not holding(green pepper)')),
                         'at the end of the task the green pepper is released')
        self.assertEqual(verify.requirement(dict(check='ground', problem='x')), 'avoid: x')

    def test_api(self):
        gen = [dict(lmp='parse_query_obj', subtask=0, code="saucepan = detect('saucepan')\nhandle = saucepan.handle\nret_val = handle"),
               dict(lmp='get_gripper_map', subtask=2, code="light = parse_query_obj('light')\nif not light.is_on:\n    pass"),
               dict(lmp='parse_query_obj', subtask=1, code="b = detect('gray base')\nret_val = b"),
               dict(lmp='get_affordance_map', subtask=1, code="lid = parse_query_obj('saucepan_lid')\nx, y, z = lid.position\n"
                                                              "(a, b, c), (d, e, f) = lid.aabb\nn = lid.normal\nk = np.pi")]
        f = facts(dict(saucepan=box([0, 0, 0.8], [0.2, 0.2, 0.1]), saucepan_lid=box([0, 0, 0.86], [0.18, 0.18, 0.02])), [], gen)
        flags = verify.check_api(f)
        self.assertEqual([(x['subtask'], x['problem'].split(':')[0]) for x in flags],
                         [(0, 'saucepan.handle'), (2, 'light.is_on'), (1, "detect('gray base')")])

    def test_syntax(self):
        f = facts({}, [], [dict(lmp='composer_ui', subtask=0, code='movable = parse_query_obj("gripper")\nexecute(movable')])
        self.assertEqual([x['check'] for x in verify.check_syntax(f)], ['syntax'])

    def test_ground_beside_and_push(self):
        geo = dict(grill=box([0.2, 0.0, 0.8], [0.4, 0.3, 0.1]), meat=box([0.2, 0.0, 0.87], [0.08, 0.08, 0.04]),
                   block=box([0.0, 0.3, 0.78], [0.05, 0.05, 0.05]), target=box([0.0, 0.1, 0.752], [0.1, 0.1, 0.004]))
        f = facts(geo, [('move to 10cm to the side of the grill', [call('gripper', ['grill'], [0.3, 0.0, 0.9], 0.0)]),
                        ('move to the right of the grill', [call('gripper', ['grill'], [0.2, 0.3, 0.9], 0.0)]),
                        ('push the block towards the green target', [call('block', ['target'], [0.0, 0.1, 0.854], 1.0)]),
                        ('push the block towards the target', [call('block', ['target'], [0.0, 0.1, 0.78], 1.0)])])
        self.assertEqual([x['subtask'] for x in verify.check_ground(f)], [0, 2])

    def test_goal_with_negated_over_and_responsible_subtask(self):
        geo = dict(grill=box([0.2, 0.0, 0.8], [0.4, 0.3, 0.1]), meat=box([0.2, 0.0, 0.87], [0.08, 0.08, 0.04]))
        subs = [('grasp the meat', [call('gripper', ['meat'], [0.2, 0.0, 0.87], 0.0, opened=True)]),
                ('back to default pose', [dict(kind='reset_to_default_pose')]),
                ('move to 10cm to the side of the grill', [call('gripper', ['grill'], [0.3, 0.0, 0.95], 0.0)]),
                ('open gripper', [call('gripper', [], None, 1.0, opened=True)])]
        flags = verify.check_goal(facts(geo, subs), goal('MeatOffGrill', 0, False))
        self.assertEqual([(x['literal'], x['subtask']) for x in flags], [('not over(meat, grill)', 2)])
        subs[2] = ('move to 10cm to the side of the grill', [call('gripper', ['grill'], [0.2, 0.3, 0.95], 0.0)])
        self.assertEqual(verify.check_goal(facts(geo, subs), goal('MeatOffGrill', 0, False)), [])
        no_release = facts(geo, subs[:2])   # grasp + default pose: still holding, no longer over the grill
        self.assertEqual([(x['literal'], x['subtask']) for x in verify.check_goal(no_release, goal('MeatOffGrill', 0, False))],
                         [('not holding(meat)', 0)])
        steak = verify.check_goal(facts(geo, subs), goal('MeatOffGrill', 1, False))   # upstream names: steak not exposed, not evaluable
        self.assertEqual([x['literal'] for x in steak], [])
        self.assertEqual(goal('MeatOffGrill', 0, True), [('not', ('holding', 'chicken')), ('not', ('over', 'chicken', 'grill'))])


if __name__ == '__main__':
    unittest.main()
