"""Each recovery method takes its intended tier on the recorded Qwen-14B programs (e2e run), replayed through
the real VoxPoser LMPs in the box world of fake_voxposer.py with injected after-grasp events.
Decision logic only: the box world is not RLBench physics, so nothing here says anything about success rates.
Plain python: `python test_recovery.py`."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import fake_voxposer as fv
import numpy as np
from effect_model import goal, point_over
from program_trace import load_recorded_calls, object_geometry
from recovery import Episode, NoH2, failure_query

RUBBISH = 'PutRubbishInBin_seed0'
LID = 'TakeLidOffSaucepan_seed0'
FULL_RUBBISH = ('composer("grasp the rubbish")\ncomposer("back to default pose")\n'
                'composer("move to the top of the bin")\ncomposer("open gripper")')


def run(method, episode=RUBBISH, task='PutRubbishInBin', events=(), respond=None, sim_limit_s=120., h2=None,
        self_occlusion='target'):
    asked = fv.recorded_llm(load_recorded_calls(fv.E2E / episode / 'program.log'), respond)
    env = fv.FakeEnv(task)
    env.on_step.extend(events)
    lmps, lmp_env = fv.make_lmps(env)
    output = Path(tempfile.mkdtemp(prefix=f'h1_{method}_'))
    instruction = json.loads((fv.E2E / episode / 'result.json').read_text())['instruction']
    ep = Episode(method, lmps, lmp_env, env, goal(task, 0, False), instruction, output, clock=lambda: env.n_motions * 0.05,
                 sim_limit_s=sim_limit_s, h2=NoH2() if h2 is None else h2, self_occlusion=self_occlusion)
    ep.trace.original['execute'] = fv.fake_execute(env, lmp_env)
    with contextlib.redirect_stdout(io.StringIO()):
        summary = ep.run()
    records = [json.loads(line) for line in (output / 'decisions.jsonl').read_text().splitlines()]
    return dict(ep=ep, env=env, summary=summary, records=records, asked=asked,
                starts=[r['index'] for r in records if r['kind'] == 'subtask_start'],
                skips=[r['index'] for r in records if r['kind'] == 'subtask_skip'],
                acted=[r for r in records if r['kind'] == 'decision' and r['tier'] != 'T0'])


def in_bin(env):   # ground truth of the box world, not the (possibly occluded) visible geometry
    (r, _), (c, size) = env.boxes['rubbish'], env.boxes['bin']
    return point_over(r, dict(aabb_min=c - size / 2, aabb_max=c + size / 2))


def slip(**kw):
    return fv.AfterGraspEvent('slip', **kw)


class Rubbish(unittest.TestCase):
    def test_no_event_every_method_runs_the_program_once(self):
        for method in ['b1', 'b2', 'b3', 'b4a', 'b4b', 'ours', 'ours_boundary']:
            r = run(method)
            self.assertEqual(r['starts'], [0, 1, 2, 3], method)
            self.assertEqual(r['acted'], [], method)
            self.assertTrue(in_bin(r['env']), method)

    def test_ours_slip_resumes_at_grasp_and_skips_valid_default_pose(self):
        r = run('ours', events=[slip()])
        (d,) = r['acted']
        self.assertEqual((d['phase'], d['tier'], d['effect'], d['need'], d['resume_at']),
                         ('mid', 'T4', ['holding', 'rubbish'], [0], 0))
        self.assertEqual(d['valid_completed'], ['back to default pose'])
        self.assertEqual((r['starts'], r['skips']), ([0, 1, 2, 0, 2, 3], [1]))
        self.assertEqual(r['summary']['n_requeries'], 0)
        self.assertTrue(in_bin(r['env']))

    def test_boundary_only_sees_the_slip_at_the_end_of_transport(self):
        r = run('ours_boundary', events=[slip()])
        (d,) = r['acted']
        self.assertEqual((d['phase'], d['tier'], d['effect'], d['need'], d['resume_at']),
                         ('end', 'T4', ['over', 'rubbish', 'bin'], [0, 2], 0))
        self.assertEqual((r['starts'], r['skips']), ([0, 1, 2, 0, 2, 3], [1]))
        self.assertTrue(in_bin(r['env']))

    def test_b3_backtracks_to_the_grasp_stage_and_repeats_every_stage(self):
        r = run('b3', events=[slip()])
        (d,) = r['acted']
        self.assertEqual((d['action'], d['to'], d['open_gripper']), ('backtrack', 0, True))
        self.assertEqual(r['starts'], [0, 1, 2, 0, 1, 2, 3])
        self.assertTrue(in_bin(r['env']))

    def test_b4a_same_plan_rung_reruns_the_whole_program(self):
        r = run('b4a', events=[slip()])
        (d,) = r['acted']
        self.assertEqual(d['action'], 'abort_attempt')
        (ladder,) = [x for x in r['records'] if x['kind'] == 'ladder']
        self.assertEqual((ladder['rung'], ladder['tier']), ('same_plan', 'T3'))
        self.assertEqual([x['name'] for x in r['records'] if x['kind'] == 'primitive'], ['retract', 'acquire'])
        self.assertEqual(r['starts'], [0, 1, 2, 0, 1, 2, 3])

    def test_b4b_routes_a_stable_target_to_execution(self):
        r = run('b4b', events=[slip()])
        (ladder,) = [x for x in r['records'] if x['kind'] == 'ladder']
        self.assertEqual((ladder['rung'], ladder['tier']), ('EXECUTION', 'T3'))
        self.assertEqual(r['starts'], [0, 1, 2, 0, 1, 2, 3])

    def test_b2_requeries_with_the_structured_failure_message(self):
        r = run('b2', events=[slip()], respond=lambda query: FULL_RUBBISH)
        (d,) = r['acted']
        self.assertEqual((d['tier'], d['action']), ('T5', 'requery'))
        (requery,) = [x for x in r['records'] if x['kind'] == 'requery']
        self.assertEqual(requery['query'], failure_query(
            'put rubbish in bin', ['grasp the rubbish', 'back to default pose'], ['holding(rubbish) became false']))
        self.assertEqual(r['asked'][-1].split('\n')[0], 'put rubbish in bin')
        self.assertEqual(r['starts'], [0, 1, 2, 0, 1, 2, 3])
        self.assertEqual(r['summary']['n_requeries'], 1)

    def test_b1_does_not_act(self):
        r = run('b1', events=[slip()])
        self.assertEqual((r['acted'], r['starts']), ([], [0, 1, 2, 3]))
        self.assertFalse(in_bin(r['env']))

    def test_ours_target_moved_reevaluates_only_its_lambda(self):
        r = run('ours', events=[fv.AfterGraspEvent('move', 'bin', np.array([0, 0.08, 0]))])
        (d,) = r['acted']
        affordance = [a for a in r['ep'].trace.artifacts if not a.dry and a.subtask == 2 and
                      a.lmp == 'get_affordance_map']
        self.assertEqual((d['tier'], d['artifacts']), ('T1', [affordance[0].id]))
        self.assertEqual(affordance[0].n_evals, 2)
        self.assertEqual(r['starts'], [0, 1, 2, 3])
        self.assertTrue(in_bin(r['env']))

    def test_target_moved_b2_requeries_b4a_retargets_in_place(self):
        move = lambda: fv.AfterGraspEvent('move', 'bin', np.array([0, 0.08, 0]))
        r = run('b2', events=[move()], respond=lambda query: FULL_RUBBISH)
        self.assertEqual([(d['phase'], d['tier'], d['problems'][0][:9]) for d in r['acted']], [('mid', 'T5', 'bin moved')])
        r = run('b4a', events=[move()])
        self.assertEqual(r['acted'], [])    # SPARK: < 10 cm is retargeted in place (refresh)
        moved = [e for x in r['records'] if x['kind'] == 'check' for e in x['events'] if e['type'] == 'moved']
        self.assertEqual(len(moved), 1)     # same detector event, reported once
        self.assertTrue(in_bin(r['env']))

    def test_robot_occlusion_is_not_motion(self):
        def cover(fraction, delta=None):
            def event(env, lifted=[]):   # during the transport descent
                if env.attached is not None and env.ee[2] > 1.4:
                    lifted.append(True)
                if lifted and env.ee[2] < 1.4 and 'bin' not in env.robot_cover:
                    env.robot_cover['bin'] = fraction
                    if delta is not None:
                        c, s = env.boxes['bin']
                        env.boxes['bin'] = (c + delta, s)
                    env.latest_obs = env.render()
            return event
        def events(r, kind):
            return [e for x in r['records'] if x['kind'] == 'check' for e in x['events'] if e['type'] == kind]
        # 40% of the bin behind the arm: the raw visible centroid shifts > 2 cm, the detector reports nothing
        r = run('ours', events=[cover(0.4)])
        self.assertEqual((events(r, 'moved'), events(r, 'occluded'), r['acted']), ([], [], []))
        env = fv.FakeEnv('PutRubbishInBin')
        before = object_geometry(env, 'bin')['centroid']
        env.robot_cover['bin'] = 0.4
        env.latest_obs = env.render()
        self.assertGreater(np.linalg.norm(object_geometry(env, 'bin')['centroid'] - before), 0.02)
        # 70% hidden while the transport approaches the bin (its affordance target): expected self-occlusion
        # (decisions.md 25), suppressed and counted for every method
        for method in ['ours', 'b2']:
            r = run(method, events=[cover(0.7)])
            self.assertEqual((events(r, 'occluded'), r['acted']), ([], []), method)
            self.assertGreater(r['summary']['suppressed_occlusions'], 0, method)
            self.assertTrue(in_bin(r['env']), method)
        # SPARK 12 cm self-radius instead (sensitivity rule): the bin is > 12 cm from the gripper -> `occluded`;
        # ours re-observes (T3) and keeps its cached maps, B2 re-queries
        r = run('ours', events=[cover(0.7)], self_occlusion='radius')
        self.assertEqual([(d['tier'], d['action']) for d in r['acted']], [('T3', 'reobserve')])
        self.assertEqual(r['acted'][0]['objects'], ['bin'])
        self.assertTrue(in_bin(r['env']))
        r = run('b2', events=[cover(0.7)], respond=lambda query: FULL_RUBBISH, self_occlusion='radius')
        self.assertIn('bin is mostly hidden (30% of its pixels visible)', r['acted'][0]['problems'])
        # a real 8 cm move behind a 40% occlusion is still a move
        r = run('ours', events=[cover(0.4, np.array([0, 0.08, 0]))])
        (moved,) = events(r, 'moved')
        self.assertAlmostEqual(moved['shift_m'], 0.08, delta=0.01)
        self.assertEqual(r['acted'][0]['tier'], 'T1')

    def test_irrelevant_object_moved_is_ignored_by_ours_and_b2(self):
        for method in ['ours', 'b2']:
            r = run(method, events=[fv.AfterGraspEvent('move', 'tomato2', np.array([0, -0.1, 0]))])
            self.assertEqual(r['acted'], [], method)
            self.assertEqual(r['starts'], [0, 1, 2, 3], method)

    def test_ours_unseen_target_reobserves_then_regenerates_suffix(self):
        def hide(env, lifted=[]):   # during the transport descent, after the transport maps were evaluated
            if env.attached is not None and env.ee[2] > 1.4:
                lifted.append(True)
            if lifted and env.ee[2] < 1.4:
                env.hidden.add('bin')
                env.latest_obs = env.render()
        for phase, event in [('mid', hide), ('start', lambda env: env.n_motions == 5 and env.hidden.add('bin'))]:
            r = run('ours', events=[event], respond=lambda query: 'composer("open gripper")')
            self.assertEqual([(d['phase'], d['tier']) for d in r['acted']][:2], [(phase, 'T3'), (phase, 'T5')])
            self.assertEqual(r['acted'][1]['start'], 2)
            (requery,) = [x for x in r['records'] if x['kind'] == 'requery']
            self.assertIn('# Problem: bin is not visible after re-observation', requery['query'])
            self.assertIn('# Keep these steps: composer("grasp the rubbish"), composer("back to default pose")',
                          requery['query'])
            self.assertEqual(r['summary']['final_program'],
                             ['grasp the rubbish', 'back to default pose', 'open gripper'])
            self.assertEqual(r['summary']['n_acquisitions'], 1)

    def test_ours_two_failed_t4_escalate_to_t5_from_the_grasp(self):
        def slip_on_every_lift(env):
            if env.attached is not None and env.ee[2] > 0.9:
                c, s = env.boxes['rubbish']
                env.boxes['rubbish'] = (np.array([0.22, 0.06, 0.775]), s)
                env.attached = None
                env.latest_obs = env.render()
        r = run('ours', events=[slip_on_every_lift], respond=lambda query: FULL_RUBBISH)
        tiers = [d['tier'] for d in r['acted']]
        self.assertEqual(tiers[:3], ['T4', 'T4', 'T5'])
        self.assertEqual(r['acted'][2]['start'], 0)

    def test_b3_unbounded_backtracking_stops_at_the_sim_time_limit(self):
        def slip_on_every_lift(env):
            if env.attached is not None and env.ee[2] > 0.9:
                env.boxes['rubbish'] = (np.array([0.22, 0.06, 0.775]), env.boxes['rubbish'][1])
                env.attached = None
                env.latest_obs = env.render()
        r = run('b3', events=[slip_on_every_lift], sim_limit_s=10.)
        self.assertEqual(r['summary']['stop'], 'sim time limit')
        self.assertGreater(len(r['acted']), 2)

    def test_h2_interface_routes_to_t2(self):
        class HoldOnce(NoH2):
            calls = []

            assessed = []

            def assess(self, env, traj_world, i):
                self.assessed.append(i)
                return dict(decision='hold') if not self.calls else None

            def execute(self, assessment, env):
                self.calls.append(assessment)
        h2 = HoldOnce()
        r = run('ours', h2=h2)
        self.assertEqual([d['tier'] for d in r['acted']], ['T2'])
        self.assertEqual(h2.calls, [dict(decision='hold')])
        # every waypoint, not only at the detector cadence; the hold at waypoint 0 ends the chunk (replan)
        self.assertEqual(h2.assessed[:4], [0, 0, 1, 2])
        self.assertEqual(r['acted'][0]['phase'], 'mid')


class Goals(unittest.TestCase):
    def test_variation_aware_goal_literals(self):
        r = run('ours')
        ep = r['ep']
        self.assertEqual(ep.goal, [('over', 'rubbish', 'bin')])        # goal('PutRubbishInBin', 0, False)
        self.assertTrue(ep.goal_met())
        ep.goal = [('not', ('over', 'rubbish', 'bin'))]
        self.assertFalse(ep.goal_met())
        ep.goal = [('not', ('holding', 'rubbish')), ('over', 'rubbish', 'bin')]
        self.assertTrue(ep.goal_met())
        # negated literals (MeatOffGrill variation 1, corrected names) never make an effect protected
        ep.goal = goal('MeatOffGrill', 1, True)
        self.assertEqual(ep.goal, [('not', ('holding', 'steak')), ('not', ('over', 'steak', 'grill'))])
        self.assertFalse(ep.protected(('holding', 'steak')))


class Metrics(unittest.TestCase):
    def test_valid_subtasks_reexecuted_and_first_tier(self):
        from recovery_metrics import episode_metrics
        rows = {}
        for method in ['ours', 'b3', 'b4a']:
            event = slip()
            r = run(method, events=[event])
            out = r['ep'].output
            t_slip = next(x['t_sim'] for x in r['records'] if x['kind'] == 'decision' and x['tier'] != 'T0') - 0.01
            (out / 'perturbations.json').write_text(json.dumps([dict(t_sim=t_slip, valid=True, required_tier='T4')]))
            (out / 'result.json').write_text(json.dumps(dict(method=method, perturb='slip', outcome='success',
                                                             final_success=True, success_ever=True,
                                                             timing_s=dict(llm_calls=12, llm=0., program=0.))))
            rows[method] = episode_metrics(out)
        self.assertEqual([x['valid_reexecuted'] for x in rows['ours']['recoveries']], [0])
        self.assertEqual([x['valid_reexecuted'] for x in rows['b3']['recoveries']], [1])   # back to default pose
        self.assertEqual([(x['tier'], x['valid_reexecuted']) for x in rows['b4a']['recoveries']], [('T3', 1)])
        self.assertEqual([rows[m]['wrong_recovery'] for m in ['ours', 'b3', 'b4a']], [False, False, True])
        self.assertEqual(rows['ours']['subtask_skips'], 1)
        self.assertIsNotNone(rows['ours']['recovery_time_s'])


class Lid(unittest.TestCase):
    def test_planned_undo_is_not_a_runtime_fault(self):
        # The program's own "open gripper" negates holding(saucepan_lid) by plan: the runtime tiers do not act.
        # The static pre-execution check that flags it moved to the program-verification agent (decisions.md 23).
        r = run('ours', LID, 'TakeLidOffSaucepan')
        self.assertEqual((r['acted'], r['starts']), ([], [0, 1, 2, 3]))
        self.assertIsNone(r['env'].attached)

    def test_baselines_execute_the_undo(self):
        for method in ['b1', 'b2', 'b3', 'b4a']:
            r = run(method, LID, 'TakeLidOffSaucepan')
            self.assertEqual(r['acted'], [], method)
            self.assertIsNone(r['env'].attached, method)


if __name__ == '__main__':
    unittest.main()
