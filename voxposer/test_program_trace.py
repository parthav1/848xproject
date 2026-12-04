"""Program recorder, dependency trace, effect rules and static undo check on the recorded programs of the
end-to-end run runs/20261126_e2e_qwen14b_bf16 (Qwen2.5-Coder-14B BF16), replayed through the real VoxPoser
LMPs with a box-world env (fake_voxposer.py). Plain python: `python test_program_trace.py`."""
import contextlib
import io
import json
import unittest

import fake_voxposer as fv
import numpy as np
from effect_model import GOALS, fmt, goal_unestablished, static_undo_check
from program_trace import ProgramTrace, SubTask, load_recorded_calls


def traced(episode, task):
    calls = load_recorded_calls(fv.E2E / episode / 'program.log')
    fv.recorded_llm(calls)
    env = fv.FakeEnv(task)
    lmps, lmp_env = fv.make_lmps(env)
    trace = ProgramTrace(lmps, lmp_env, env, clock=lambda: 0.0)
    instruction = json.loads((fv.E2E / episode / 'result.json').read_text())['instruction']
    with contextlib.redirect_stdout(io.StringIO()):
        texts = trace.plan(instruction)
        trace.set_program([SubTask(i, t) for i, t in enumerate(texts)], 'initial')
        trace.dry_run(0, dict(held=set(), gripper=1.0, ee=env.get_ee_pos(), over={}))
    return trace, env


def effects(trace):
    return [([fmt(e) for e in s.establishes], [fmt(e) for e in s.negates], [fmt(e) for e in s.requires])
            for s in trace.subtasks]


class RecordedPrograms(unittest.TestCase):
    def test_log_parser_matches_language_calls(self):
        for episode in ['TakeLidOffSaucepan_seed0', 'PutRubbishInBin_seed0', 'SlideBlockToTarget_seed0']:
            parsed = load_recorded_calls(fv.E2E / episode / 'program.log')
            raw = json.loads((fv.E2E / episode / 'language_calls.json').read_text())
            # first occurrence of every (lmp, query) is a real API call, in order
            seen, first = set(), []
            for name, query, code in parsed:
                if (name, query) not in seen:
                    seen.add((name, query))
                    first.append(code)
            self.assertEqual(first, [c['generated_code'].replace('```', '').replace('python', '').strip()
                                     for c in raw])

    def test_lid_program_tree_and_static_undo(self):
        trace, _ = traced('TakeLidOffSaucepan_seed0', 'TakeLidOffSaucepan')
        self.assertTrue(trace.planner_calls[0]['linear'])
        self.assertEqual([s.text for s in trace.subtasks], ['grasp the saucepan_lid', 'back to default pose',
                                                           'move to 10cm above the saucepan', 'open gripper'])
        self.assertEqual(effects(trace), [(['holding(saucepan_lid)'], [], []), ([], [], []),
                                          (['over(saucepan_lid, saucepan)'], [], ['holding(saucepan_lid)']),
                                          ([], ['holding(saucepan_lid)'], [])])
        threats = static_undo_check(trace.subtasks, GOALS['TakeLidOffSaucepan'])
        self.assertEqual(threats, [dict(subtask=3, text='open gripper', effect=('holding', 'saucepan_lid'),
                                        established_by=0, needed_by='goal')])
        # read-sets: sub-task 0 maps read the lid, sub-task 2 the saucepan, the movable reads the gripper
        reads = {(a.subtask, a.lmp, a.query): sorted(a.reads) for a in trace.artifacts if a.parent is None}
        self.assertEqual(reads[(0, 'get_affordance_map', 'a point at the center of the saucepan_lid')], ['saucepan_lid'])
        self.assertEqual(reads[(0, 'get_gripper_map', 'open everywhere except 1cm around the saucepan_lid')],
                         ['saucepan_lid'])
        self.assertEqual(reads[(2, 'get_affordance_map', 'a point 10cm above the saucepan')], ['saucepan'])
        self.assertEqual(reads[(0, 'parse_query_obj', 'gripper')], ['gripper'])
        self.assertEqual(reads[(3, 'get_gripper_map', 'open everywhere')], [])
        nested = [a for a in trace.artifacts if a.parent is not None]
        self.assertTrue(all(trace.artifacts[a.parent].lmp.startswith('get_') and a.lmp == 'parse_query_obj'
                            for a in nested))

    def test_rubbish_and_slide_have_no_threat(self):
        trace, _ = traced('PutRubbishInBin_seed0', 'PutRubbishInBin')
        self.assertEqual(effects(trace), [(['holding(rubbish)'], [], []), ([], [], []),
                                          (['over(rubbish, bin)'], [], ['holding(rubbish)']),
                                          ([], ['holding(rubbish)'], [])])
        self.assertEqual(static_undo_check(trace.subtasks, GOALS['PutRubbishInBin']), [])
        trace, _ = traced('SlideBlockToTarget_seed0', 'SlideBlockToTarget')
        self.assertEqual([s.text for s in trace.subtasks],
                         ['grasp the block', 'back to default pose', 'push the block towards the target'])
        # the push moves the block itself (object-centric movable): over(block, target), no holding needed
        self.assertEqual(effects(trace), [(['holding(block)'], [], []), ([], [], []), (['over(block, target)'], [], [])])
        self.assertEqual(static_undo_check(trace.subtasks, GOALS['SlideBlockToTarget']), [])

    def test_wrong_object_program_is_not_an_undo(self):
        trace, _ = traced('TakeLidOffSaucepan_seed1', 'TakeLidOffSaucepan')
        self.assertEqual(effects(trace), [(['holding(saucepan)'], [], []), ([], [], [])])
        self.assertEqual(static_undo_check(trace.subtasks, GOALS['TakeLidOffSaucepan']), [])
        self.assertEqual(goal_unestablished(trace.subtasks, GOALS['TakeLidOffSaucepan']), [('holding', 'saucepan_lid')])

    def test_static_check_rules(self):
        def sub(est=(), neg=(), req=()):
            s = SubTask(0, 'x')
            s.establishes, s.negates, s.requires = list(est), list(neg), list(req)
            return s
        h, o = ('holding', 'a'), ('over', 'a', 'b')
        # release between grasp and the transport that needs the grasp: threat even if the goal does not need it
        threats = static_undo_check([sub([h]), sub(neg=[h]), sub([o], req=[h])], goal=[o])
        self.assertEqual([(t['subtask'], t['needed_by']) for t in threats], [(1, [2])])
        # released then re-grasped before the goal: no threat
        self.assertEqual(static_undo_check([sub([h]), sub(neg=[h]), sub([h])], goal=[h]), [])


class RuntimeTrace(unittest.TestCase):
    def test_cached_lambdas_reevaluate_only_when_invalidated(self):
        trace, env = traced('PutRubbishInBin_seed0', 'PutRubbishInBin')
        trace.cache_maps = True
        trace.begin_subtask(2)
        trace.original['execute'] = lambda movable, affordance_map=None, **maps: affordance_map
        with contextlib.redirect_stdout(io.StringIO()):
            trace.lmps['composer_ui'](trace.subtasks[2].text)
        affordance = trace.current.calls[0]['fns']['affordance_map']
        first = np.argwhere(affordance().array > 0)
        art = affordance.artifact
        self.assertEqual((art.lmp, sorted(art.reads), art.n_evals), ('get_affordance_map', ['bin'], 1))
        c, s = env.boxes['bin']
        env.boxes['bin'] = (c + [0, 0.08, 0], s)
        env.latest_obs = env.render()
        self.assertTrue(np.array_equal(np.argwhere(affordance().array > 0), first))   # cached: stale on purpose
        self.assertEqual(art.n_evals, 1)
        trace.invalidate([art.id])
        moved = np.argwhere(affordance().array > 0)
        self.assertEqual(art.n_evals, 2)
        self.assertGreater(moved[0][1] - first[0][1], 4)   # about 0.08 m / 0.0131 m voxels in y
        self.assertAlmostEqual(art.reads['bin']['centroid'][1], c[1] + 0.08)


if __name__ == '__main__':
    unittest.main()
