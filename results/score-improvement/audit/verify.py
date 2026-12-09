"""Verify the final five-task evaluations and the previous four-task repeat. Run from the 848x repository root."""
import csv
import hashlib
import json
import pickle
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np

OUT = Path('results/score-improvement/audit')
RUN = OUT.parent
UPSTREAM = Path('.cache/spark-avoidance/third_party/LIBERO-PRO/libero/libero')
BASELINE = Path('results/heldout_per_task.csv')
SNAPSHOT = OUT / 'final-skills-source.tar.gz'
PREVIOUS = RUN / 'provenance/four-skills-source.tar.gz'
MANIFEST = RUN / 'provenance/final-skills.tsv'
POLICY = 'spark/src/spark_bench/libero_pro/'
SPEC = {
    2: ('put_the_wine_bottle_on_top_of_the_cabinet', 'bowl', 'specialist_bowl'),
    4: ('put_the_bowl_on_top_of_the_cabinet', 'plate_drawer', 'specialist_plate_drawer'),
    6: ('put_the_cream_cheese_in_the_bowl', 'bowl', 'specialist_bowl'),
    7: ('turn_on_the_stove', 'stove', 'specialist_stove'),
    9: ('put_the_wine_bottle_on_the_rack', 'rack', 'score_rack'),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_goal(path):
    return json.loads(path.read_text())['perturbations']['task']['task_details'][0]


def read_snapshot(path):
    with tarfile.open(path) as archive:
        return {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}


def policy_digest(sources, module):
    return sha(sources[POLICY + module + '.py'] + sources[POLICY + 'visual_skills.py'] +
               sources['spark/scripts/eval_visual_skill.py'])


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    with BASELINE.open() as f:
        baseline = list(csv.DictReader(f))
    historical = {int(row['task'][1:]): int(row['ours']) for row in baseline if re.fullmatch(r't\d+', row['task'])}
    assert sum(historical.values()) == int(baseline[-1]['ours'])
    sources = read_snapshot(SNAPSHOT)
    prior_sources = read_snapshot(PREVIOUS)
    assert sources[str(MANIFEST)] == MANIFEST.read_bytes()
    manifest = dict(line.split() for line in MANIFEST.read_text().splitlines())
    assert set(manifest) == set(map(str, SPEC))
    repeated = []
    tasks = []
    episodes = []
    layouts = {}
    official_hashes = set()
    stove_angles = []
    stove_terminal = []
    placement_change = []
    for task, (stem, skill, module) in SPEC.items():
        state_archive = UPSTREAM / 'init_files/libero_goal_task' / (stem + '.pruned_init')
        bddl = UPSTREAM / 'bddl_files/libero_goal_task' / (stem + '.bddl')
        instruction = re.search(r'\(:language\s+([^()]+)\)', bddl.read_text()).group(1).strip()
        # These are trusted upstream LIBERO initial-state arrays in the PyTorch zip format.
        with zipfile.ZipFile(state_archive) as z:
            states = pickle.loads(z.read('archive/data.pkl'))
        assert states.shape == (50, 79)
        if task == 7:
            assert np.all(states[25:, 41] == 0)
        fingerprint = policy_digest(sources, module)
        assert fingerprint == manifest[str(task)]
        prior_policy = POLICY + module + '.py'
        if prior_policy in prior_sources:
            assert sources[prior_policy] == prior_sources[prior_policy]
        official = []
        for idx in range(25, 50):
            path = RUN / 'eval-final' / f'task{task}-state{idx}.json'
            d = json.loads(path.read_text())
            state_hash = sha(np.asarray(states[idx]).tobytes())
            assert (d['task'], d['state'], d['instruction'], d['policy']) == (task, idx, instruction, skill)
            assert d['init_state_sha256'] == state_hash and d['fingerprint'] == fingerprint
            assert d['details']['visual_skill'] == skill and type(d['success']) is bool
            assert state_hash not in official_hashes
            official_hashes.add(state_hash)
            official.append(d['success'])
            if prior_policy in prior_sources:
                prior_path = RUN / 'eval' / path.name
                prior = json.loads(prior_path.read_text())
                assert all(prior[key] == d[key] for key in ('state', 'task', 'instruction', 'policy', 'init_state_sha256'))
                assert prior['fingerprint'] == policy_digest(prior_sources, module)
                assert prior['success'] is d['success']
                repeated.append(dict(task=task, state=idx, official_success=d['success'],
                                     earlier_controls=prior['controls'], final_controls=d['controls'],
                                     controls_equal=prior['controls'] == d['controls'],
                                     diagnostics_equal=prior['details'] == d['details'],
                                     earlier_source=str(prior_path), final_source=str(path),
                                     earlier_fingerprint=prior['fingerprint'], final_fingerprint=fingerprint))
            if task == 7:
                stove_angles.append(d['details']['observed_off_angle_rad'])
            episodes.append(dict(split='official', task=task, instruction=instruction, state_or_seed=idx,
                                 success=d['success'], result=str(path), reset_source=str(state_archive),
                                 reset_sha256=state_hash, policy_sha256=fingerprint))

        path = RUN / 'randomized' / f'task{task}' / 'goal.json'
        cfg = json.loads(path.read_text())
        assert cfg['trial_offset'] == 3100 and cfg['num_trials'] == 5
        native = read_goal(path)
        assert native['instruction'] == instruction and native['task_id'] == task
        assert len(native['trials']) == len(native['trial_meta']) == 5
        for index, (ok, meta) in enumerate(zip(native['trials'], native['trial_meta'])):
            seed = cfg['trial_offset'] + index
            assert ok is meta['success'] and meta['trial'] == index and meta['visual_skill'] == skill
            assert meta['n_llm_calls'] == meta['n_detect_calls'] == meta['n_sam3_prompts'] == 0
            trace = path.parent / 'trace' / f'T{seed}.npz'
            with np.load(trace, allow_pickle=False) as z:
                info = json.loads(z['info'].item())
            names = info['body_names']
            assert names == ['akita_black_bowl_1_main', 'cream_cheese_1_main', 'wine_bottle_1_main', 'plate_1_main']
            xyz = np.asarray(info['initial_bodies'], dtype='<f4')
            if seed in layouts:
                np.testing.assert_array_equal(layouts[seed], xyz)
            layouts[seed] = xyz
            # Flat MuJoCo state = time, robot qpos, free-joint translations and quaternions, etc.
            src_x = np.array([10, 17, 24, 31])
            archived_xy = np.stack([states[seed % len(states), src_x], states[seed % len(states), src_x + 1]], axis=1)
            change = float(np.max(np.linalg.norm(xyz[:, :2] - archived_xy, axis=1)))
            assert change > 0.005
            placement_change.append(change)
            if task == 7:
                stove_terminal.append(meta['terminal_state']['joints']['flat_stove_1_button'])
            episodes.append(dict(split='randomized', task=task, instruction=instruction, state_or_seed=seed,
                                 success=ok, result=str(path), reset_source=str(trace),
                                 reset_sha256=sha(xyz.tobytes()), policy_sha256=''))
        tasks.append(dict(task=task, instruction=instruction, official_n=25, archived_successes=historical[task],
                          official_successes=sum(official), official_failures=[25+i for i,v in enumerate(official) if not v],
                          randomized_n=5, randomized_successes=sum(native['trials']),
                          randomized_failures=[3100+i for i,v in enumerate(native['trials']) if not v],
                          state_archive=str(state_archive), bddl=str(bddl), policy_sha256=fingerprint))

    layout_hashes = {str(seed): sha(xyz.tobytes()) for seed,xyz in sorted(layouts.items())}
    assert len(set(layout_hashes.values())) == 5
    smoke = read_goal(RUN / 'native-smoke/goal.json')
    direct = json.loads((RUN / 'dev/rack/task9-state3.json').read_text())
    assert smoke['trial_offset'] == direct['state'] == 3
    assert smoke['task_id'] == direct['task'] == 9 and smoke['trials'] == [direct['success']]
    total = sum(historical.values())
    changed = sum(t['official_successes'] for t in tasks)
    archived_changed = sum(t['archived_successes'] for t in tasks)
    random = sum(t['randomized_successes'] for t in tasks)
    repeats_n = len(repeated)
    assert repeats_n == 100
    assert len(episodes) == 150 and len(official_hashes) == 125
    summary = {
        'scope': 'Five-task specialist evaluation and repeatability of the original four task IDs.',
        'paths_relative_to': '848x repository root',
        'baseline_csv': str(BASELINE), 'baseline_method_column': 'ours', 'baseline_goal_task_successes': total,
        'baseline_goal_task_n': 250, 'baseline_changed_successes': archived_changed,
        'official_changed_successes': changed, 'official_changed_n': len(official_hashes),
        'net_successes_on_changed_tasks': changed-archived_changed,
        'unchanged_archived_successes': total-archived_changed, 'unchanged_archived_n': 250 - len(official_hashes),
        'mixed_source_total_successes': total-archived_changed+changed, 'mixed_source_total_n': 250,
        'randomized_successes': random, 'randomized_n': len(episodes) - len(official_hashes), 'tasks': tasks,
        'source_snapshot': str(SNAPSHOT), 'source_snapshot_sha256': sha(SNAPSHOT.read_bytes()),
        'fingerprint_manifest': str(MANIFEST),
        'repeatability': {
            'previous_snapshot': str(PREVIOUS), 'previous_snapshot_sha256': sha(PREVIOUS.read_bytes()),
            'task_ids': sorted(set(r['task'] for r in repeated)), 'repeated_episodes': repeats_n,
            'matching_reset_hashes': repeats_n, 'matching_terminal_results': repeats_n,
            'matching_controls': sum(r['controls_equal'] for r in repeated),
            'matching_diagnostic_dicts': sum(r['diagnostics_equal'] for r in repeated),
            'control_differences': [dict(task=r['task'],state=r['state'], earlier=r['earlier_controls'],final=r['final_controls']) for r in repeated if not r['controls_equal']],
            'source': str(OUT/'repeated-episodes.csv'),
            'interpretation': 'Both official runs produced the same outcome for every repeated episode. Some trajectories and diagnostics varied. The final dispatcher fingerprint changed after adding the new plate route. The existing controller files retained their original contents.'
        },
        'official_verification': 'All 125 recorded initialization SHA-256 digests equal the indexed upstream array bytes. All are distinct. Each logged controller digest matches the archived policy, dispatcher and evaluator concatenated in that order. Transitive dependencies fall outside these digests.',
        'official_reset': 'The focused evaluator seeds the simulator, resets, loads the indexed official state, idles for ten controls with cameras paused, takes the next idle step and renders current RGB-D before dispatch.',
        'terminal_protocol': 'The dispatcher supplies camera and robot observation keys, masks step reward, done and info, runs the skill, idles up to 40 controls and checks benchmark success at termination. The simulator uses internal ground truth to compute the terminal predicate. Review of the four controllers and shared helpers found camera geometry and robot proprioception used for control. Native terminal-state diagnostics and the randomized reset trace contain ground truth for analysis only.',
        'native_execution': 'Native run_libero_pro uses spark_bench.fair.execution.run_spark_on_libero_env and calls the same visual_skills.route and execute. An official native smoke run and direct evaluator both failed task 9 on state 3. Randomized trials used the native path. The five-task official run used the focused evaluator.',
        'native_smoke_sources': [str(RUN/'native-smoke/goal.json'),str(RUN/'dev/rack/task9-state3.json')],
        'randomized_jobs': [
            {'job': 8813763, 'task_ids': [2, 6, 7, 9], 'launcher': str(RUN/'randomized/run.sbatch')},
            {'job': 8813863, 'task_ids': [4], 'launcher': str(RUN/'randomized/plate.sbatch')}
        ],
        'randomized_reset': 'Seeds 3100 through 3104 load the modulo-indexed official state first, then call env.reset() again to sample fresh free-body placements. Traces record initial XYZ after ten idle steps. All five tasks share the same arrangement for a given seed. This gives five distinct arrangements across 25 task episodes.',
        'randomized_layout_sha256_float32_le_xyz': layout_hashes,
        'randomized_positions_body_order': names,
        'randomized_span_xy_cm': (100*np.ptp(np.stack(list(layouts.values()))[:, :, :2].astype(float), axis=0)).round(2).tolist(),
        'randomized_smallest_max_body_xy_change_from_same_official_index_cm': round(100*min(placement_change),3),
        'randomized_provenance': 'Native result files identify the selected skill and contain zero model and detector calls. Native files omit source fingerprints. Official record fingerprints are individually verified.',
        'stove': {'initial_official_knob_qpos_rad': 0.0,
                  'goal_predicate': 'flat_stove.turn_off returns qpos < 0',
                  'observed_off_angle_official_range_rad': [min(stove_angles), max(stove_angles)],
                  'randomized_terminal_knob_qpos_range_rad': [min(stove_terminal),max(stove_terminal)],
                  'development_idle_successes': '0/12', 'source': str(RUN/'stove/README.md')},
        'limitations': [
            'The aggregate 228/250 combines archived outcomes for five tasks with new outcomes for five. It is a retrospective comparison on a previously reported split. Baseline findings informed task selection. There is no fresh all-task measurement in this audit.',
            'Historical inputs available here are per-task counts. Per-state historical outcomes were not verified, so the net improvement does not identify individual historical flips.',
            'The five task IDs represent four distinct instructions. Tasks 2 and 6 use the same bottle and bowl and have distinct official state hashes.',
            'Instruction-specific controllers use known appearances, camera calibration and specialized motions. No language model was invoked for these skills. This comparison does not isolate voxel avoidance, measure a model improvement or establish general-purpose planning.',
            'The stove reset fixes the joint at zero, immediately adjacent to the strict negative success threshold. A small turn suffices. These trials provide no test of turning a stove off from a fully on position.',
            'The five development layouts perturb the same objects by centimeters. They do not test different assets, dynamic obstacles, broad pose changes or a blind new benchmark.'
        ],
    }
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    write_csv(OUT/'episodes.csv', episodes)
    write_csv(OUT/'repeated-episodes.csv', repeated)
    print(f'Official {changed}/{len(official_hashes)}. Archived {archived_changed}/{len(official_hashes)}. '
          f'Randomized {random}/{summary["randomized_n"]} on {len(layouts)} layouts.')


if __name__ == '__main__':
    run()
