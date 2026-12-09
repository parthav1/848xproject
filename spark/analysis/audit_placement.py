"""Audit matched terminal scores and actual interventions in the placement evaluation."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path


BASELINE = ('baseline/spark', 'baseline/ours')
PLACEMENT = ('placement/geometry', 'placement/controlled')
DYNAMIC = ('frozen_direct', 'retarget_direct', 'retarget_cached_map', 'retarget_fresh_map')
NARROW = (2, 6, 9)
BOWL = (2, 6)
BOWL_BODY = 'akita_black_bowl_1_main'


def configuration():
    groups = {arm: tuple(range(10)) for arm in BASELINE}
    groups.update({arm: NARROW for arm in PLACEMENT})
    groups.update({f'dynamic/{condition}/{arm}': BOWL
                   for condition in ('static', 'moving') for arm in DYNAMIC})
    return groups


def record_resets(root: Path) -> None:
    """Fingerprint the official dataset arrays independently of the episode files."""
    import numpy as np
    from spark_bench.fair.env import ProSuite

    suite = ProSuite('libero_goal', 'libero_goal_task')
    manifest = {}
    for task in range(suite.n_tasks):
        states = suite.get_task_init_states(task)
        manifest[str(task)] = {
            'bddl_file': Path(suite.get_task_bddl_file_path(task)).name,
            'bddl_sha256': hashlib.sha256(Path(suite.get_task_bddl_file_path(task)).read_bytes()).hexdigest(),
            'instruction': suite.get_task(task).language,
            'states': [hashlib.sha256(np.asarray(state).tobytes()).hexdigest() for state in states],
        }
    root.mkdir(parents=True, exist_ok=True)
    (root / 'official-resets.json').write_text(json.dumps(manifest, indent=2) + '\n')


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def terminal_table_measure(xyz, geometry):
    """Compute bowl-centre margin and height in the physical tabletop's coordinate frame."""
    if xyz is None or 'table_rotation' not in geometry:
        return None, None
    rotation = geometry['table_rotation']
    half_size = geometry['table_half_size']
    relative = [a - b for a, b in zip(xyz, geometry['table_center_xyz'])]
    local = [sum(rotation[i][j] * relative[i] for i in range(3)) for j in range(3)]
    return min(half_size[j] - abs(local[j]) for j in (0, 1)), local[2] - half_size[2]


def read_episode(meta, group, task, state, manifest, shift_cm):
    digest = meta['official_reset_sha256']
    if digest != manifest[str(task)]['states'][state]:
        raise ValueError(f'{group}/t{task}/s{state}: official starting state mismatch')
    movement = meta.get('bowl_shift', {})
    triggered = bool(movement.get('triggered', False))
    if group.startswith('dynamic/'):
        moving = group.split('/')[1] == 'moving'
        if movement.get('requested_shift_cm') != (shift_cm if moving else 0):
            raise ValueError(f'{group}/t{task}/s{state}: wrong shift request')
    displacement = None
    terminal_margin = terminal_height = None
    geom = movement.get('checkpoint_geometry', {})
    if triggered:
        delta = [(b-a)*100 for a, b in zip(movement['before_xyz'], movement['after_xyz'])]
        requested = [0.0, movement['requested_shift_cm'], 0.0]
        if not all(math.isclose(actual, target, abs_tol=1e-6) for actual, target in zip(delta, requested)):
            raise ValueError(f'{group}/t{task}/s{state}: measured shift {delta}, expected {requested}')
        displacement = round(delta[1], 7)
        bowl_final = meta.get('terminal_state', {}).get('bodies', {}).get(BOWL_BODY)
        terminal_margin, terminal_height = terminal_table_measure(bowl_final, geom)
    events = meta.get('bowl_transits', [])
    estimates = meta.get('placement_estimates', [])
    fusions = meta.get('avoidance_maps', [])
    retargeted = [e for e in events if e['target_refresh'] == 'retargeted']
    # Retargeting checks may run again on a retry. Only the first reached checkpoint
    # saw the scripted shift; later corrections can be responses to the robot's actions.
    first = next((e for e in events if e['target_refresh'] != 'checkpoint_unreached'), {})
    correction_error = None
    if triggered and first:
        correction = first['correction_xy_m']
        correction_error = math.hypot(100 * correction[0], 100 * correction[1] - displacement)
    tree = meta.get('bt_yaml')
    error = str(meta.get('error', ''))
    row = dict(group=group, task=task, state=state, success=meta['success'], reset_sha256=digest,
               plan_sha256=hashlib.sha256(tree.encode()).hexdigest() if isinstance(tree, str) and tree else '',
               planner=meta.get('planner', ''), sim_steps=meta.get('sim_steps'),
               estimates=len(estimates), support_used=any(e['support_xyz'] is not None for e in estimates),
               descent_used=bool(meta.get('placement_descents')), checkpoint=triggered,
               checkpoint_step=movement.get('sim_step'), shift_y_cm=displacement,
               retargeted=bool(retargeted), first_refresh=first.get('target_refresh', ''),
               first_correction_error_cm=correction_error,
               map_refresh_requested=any(e['map_refreshed'] for e in events),
               map_fused=any(m.get('n_points', 0) > 0 for m in fusions),
               fresh_map_fused=any(m.get('n_points', 0) > 0 and 'agentview_midplace' in m.get('frames', [])
                                   for m in fusions),
               geometric_paths=any(p.get('path_found') for p in meta.get('avoidance', [])),
               checkpoint_center_edge_margin_m=geom.get('bowl_center_xy_edge_margin_m'),
               checkpoint_height_above_table_m=geom.get('bowl_center_height_above_table_m'),
               terminal_center_edge_margin_m=terminal_margin, terminal_height_above_table_m=terminal_height,
               deepest_other_contact_m=min((c['distance_m'] for c in geom.get('contacts', [])
                                            if c['geom'] != 'table_collision'), default=None),
               diagnostic_error=movement.get('checkpoint_geometry_error', ''),
               runner_error=error, infrastructure_review=bool(error and 'terminated episode' not in error))
    if row['fresh_map_fused'] and not group.endswith('retarget_fresh_map'):
        raise ValueError(f'{group}: unexpected post-intervention map')
    if row['retargeted'] and group.endswith('frozen_direct'):
        raise ValueError(f'{group}: unexpected visual retarget')
    return row


def comparisons():
    yield 'baseline/spark', 'baseline/ours', range(10)
    for left, right in combinations(('baseline/ours', *PLACEMENT), 2):
        yield left, right, NARROW
    for condition in ('static', 'moving'):
        for left, right in zip(DYNAMIC, DYNAMIC[1:]):
            yield f'dynamic/{condition}/{left}', f'dynamic/{condition}/{right}', BOWL
    for arm in DYNAMIC:
        yield f'dynamic/static/{arm}', f'dynamic/moving/{arm}', BOWL


def compare(left, right, tasks, left_arm, right_arm):
    by_key = lambda rows: {(r['task'], r['state']): r for r in rows if r['task'] in tasks}
    a, b = by_key(left), by_key(right)
    if not a or not b or set(a) != set(b):
        return None
    gain = sum(not row['success'] and b[k]['success'] for k, row in a.items())
    loss = sum(row['success'] and not b[k]['success'] for k, row in a.items())
    recorded = [k for k in a if a[k]['plan_sha256'] and b[k]['plan_sha256']]
    same_plan = [k for k in recorded if a[k]['plan_sha256'] == b[k]['plan_sha256']]
    return dict(first=left_arm, second=right_arm, tasks=','.join(map(str, tasks)),
                matched=len(a), first_success=sum(r['success'] for r in a.values()),
                second_success=sum(r['success'] for r in b.values()), gains=gain, losses=loss,
                both_plans_recorded=len(recorded), exact_plan_text_matches=len(same_plan),
                same_plan_first_success=sum(a[k]['success'] for k in same_plan),
                same_plan_second_success=sum(b[k]['success'] for k in same_plan))


def summarize(group, tasks, rows):
    subset = [r for r in rows if r['task'] in tasks]
    error = [r['first_correction_error_cm'] for r in subset if r['first_correction_error_cm'] is not None]
    total = lambda name: sum(bool(r[name]) for r in subset)
    negative = lambda field: sum(r[field] is not None and r[field] < 0 for r in subset)
    return dict(group=group, tasks=','.join(map(str, tasks)), episodes=len(subset),
                successes=total('success'), support_estimated=total('support_used'),
                descent_used=total('descent_used'), checkpoints=total('checkpoint'),
                physically_shifted=total('shift_y_cm'), visual_retargets=total('retargeted'),
                map_refresh_requests=total('map_refresh_requested'),
                episodes_with_map_fusion=total('map_fused'), actual_midplace_fusions=total('fresh_map_fused'),
                with_checkpoint_geometry=sum(r['checkpoint_center_edge_margin_m'] is not None for r in subset),
                checkpoint_center_outside_table_xy=negative('checkpoint_center_edge_margin_m'),
                terminal_center_outside_table_xy=negative('terminal_center_edge_margin_m'),
               terminal_origin_dropped_over_2cm=sum(
                   r['terminal_height_above_table_m'] is not None
                   and r['checkpoint_height_above_table_m'] is not None
                   and r['terminal_height_above_table_m'] < r['checkpoint_height_above_table_m'] - .02
                   for r in subset),
                median_first_correction_error_cm=round(statistics.median(error), 3) if error else None,
                runner_errors_to_review=total('infrastructure_review'))


def audit(root: Path, offset: int, n: int, shift_cm: float, reset_manifest: Path, smoke=False):
    manifest = json.loads(reset_manifest.read_text())
    groups = configuration()
    if smoke:
        groups = {'baseline/ours': (2,), 'placement/geometry': (2,), 'placement/controlled': (9,),
                  **{f'dynamic/moving/{arm}': (2,) for arm in DYNAMIC},
                  'dynamic/moving/retarget_fresh_map': BOWL}
    records = defaultdict(list)
    missing = []
    for group, tasks in groups.items():
        for task in tasks:
            path = root / group / f'task{task}' / 'goal.json'
            if not path.exists():
                missing.append(str(path.relative_to(root)))
                continue
            result = json.loads(path.read_text())
            data = result['perturbations']['task']['task_details']
            if (result['suite'], result['trial_offset'], result['num_trials'], len(data)) != ('goal', offset, n, 1):
                raise ValueError(f'{path}: wrong dataset, starting index, or trial count')
            d = data[0]
            if d['task_id'] != task or d['instruction'] != manifest[str(task)]['instruction'] or 'error' in d:
                raise ValueError(f'{path}: task/instruction mismatch or failed task')
            rows = d['trial_meta']
            if [r['trial'] for r in rows] != list(range(n)) or d['trials'] != [r['success'] for r in rows]:
                raise ValueError(f'{path}: duplicate/missing trials or inconsistent native outcomes')
            if any(type(r['success']) is not bool for r in rows):
                raise ValueError(f'{path}: unexpected success encoding')
            if any('terminal_state' not in r for r in rows):
                raise ValueError(f'{path}: missing physical terminal-state record')
            if not math.isclose(sum(d['trials'])/n, d['success_rate']):
                raise ValueError(f'{path}: inconsistent reported success rate')
            records[group].extend(read_episode(r, group, task, offset+r['trial'], manifest, shift_cm) for r in rows)
    pairs = []
    for left, right, tasks in comparisons():
        for selection in [tasks, *((t,) for t in tasks)]:
            row = compare(records[left], records[right], selection, left, right)
            if row is not None and row['matched'] == len(selection)*n:
                pairs.append(row)
    scores = []
    for group, tasks in groups.items():
        scores.append(summarize(group, tasks, records[group]))
        if len(tasks) > 1:
            scores.extend(summarize(group, (task,), records[group]) for task in tasks)
    return {'expected_rollouts': n*sum(map(len, groups.values())), 'missing': missing,
            'scores': scores, 'paired': pairs}, [r for subset in records.values() for r in subset]


def write_report(root, report, episodes, offset, n, shift_cm):
    scores = {(r['group'], r['tasks']): r for r in report['scores']}
    pairs = {(r['first'], r['second'], r['tasks']): r for r in report['paired']}
    def cell(arm, tasks):
        r = scores[arm, tasks]
        return f"{r['successes']}/{r['episodes']}"

    tasks = ','.join(str(i) for i in range(10))
    by_task = lambda group, t: scores[group, str(t)]['successes']
    groups = [*BASELINE, *PLACEMENT]
    lines = ['# Geometry-aware placement and halfway bowl movement',
             '',
             f"All {len(episodes):,} assignments produced a simulator terminal record. "
             f"Each arm used its assigned task IDs and official states {offset}–{offset+n-1}. "
             "Every episode's starting state matched the corresponding LIBERO-PRO dataset array byte for byte. "
             "[Protocol](PROTOCOL.md) · [Reset hashes](official-resets.json) · [Episode table](audit/episodes.csv)",
             '', '## Static placement', '',
             f"Fresh Strict SPARK scored **{cell(BASELINE[0], tasks)}** and the fresh push-servo plus "
             f"IoU-deduplication baseline scored **{cell(BASELINE[1], tasks)}**. The published counts for "
             "the same benchmark were 116/250 and 141/250. [Historical per-task scores](../heldout_per_task.csv)",
             '', '| Task | Strict SPARK | Push servo + dedupe | Geometry | Geometry + controlled descent |',
             '|---|---:|---:|---:|---:|']
    descriptions = {2: 't2 · Bottle in bowl', 6: 't6 · Bottle in bowl', 9: 't9 · Cheese on rack'}
    for t in NARROW:
        lines.append(f"| {descriptions[t]} | " + ' | '.join(cell(arm, str(t)) for arm in groups) + ' |')
    narrow = ','.join(map(str, NARROW))
    combined = [sum(by_task(arm, t) for t in NARROW) for arm in groups]
    lines.append('| All three | ' + ' | '.join(f'{s}/{n*3}' for s in combined) + ' |')
    geometry_pair = pairs[BASELINE[1], PLACEMENT[0], narrow]
    descent_pair = pairs[PLACEMENT[0], PLACEMENT[1], narrow]
    other = scores[BASELINE[1], tasks]['successes'] - geometry_pair['first_success']
    composite = other + geometry_pair['second_success']
    lines += ['', 'The controller fits the bowl rim and estimates its interior support height from RGB-D. '
              'For the rack, it selects a point on the lower visible slats. The destination label chooses the rule. '
              f"Across matched starts, alignment gained **{geometry_pair['gains']}** placements and lost "
              f"**{geometry_pair['losses']}** relative to the fresh baseline. Among the "
              f"{geometry_pair['exact_plan_text_matches']} starts with byte-identical initial plans, "
              f"the baseline succeeded {geometry_pair['same_plan_first_success']} times and alignment "
              f"succeeded {geometry_pair['same_plan_second_success']} times. Adding controlled descent gained "
              f"{descent_pair['gains']} and lost {descent_pair['losses']} relative to alignment alone. "
              '[Paired outcomes](audit/paired.csv) · [Static bowl recordings selected after scoring](media/static-bowl-examples.md)',
              '', f"For comparison with the historical 250-trial number, combining the **{geometry_pair['second_success']}/{len(NARROW)*n}** "
              f"measured geometry successes with the **{other}/{(10-len(NARROW))*n}** measured baseline successes "
              f"on the other seven tasks gives **{composite}/{10*n}**. This is a composite across runs. "
              'The geometry policy itself was evaluated on the three target tasks.']
    lines += ['', 'The software can fall back when the masked point cloud does not support a geometry estimate. '
              f"Geometry was actually used in **{scores[PLACEMENT[0], narrow]['support_estimated']}/{n*3}** "
              f"geometry-only episodes and **{scores[PLACEMENT[1], narrow]['support_estimated']}/{n*3}** "
              f"controlled episodes. A controlled descent was recorded in "
              f"**{scores[PLACEMENT[1], narrow]['descent_used']}/{n*3}** controlled episodes.",
              '', '## Dynamic bowl', '',
              f"At the halfway transport checkpoint the evaluator requested a +{shift_cm:g} cm world-Y bowl shift "
              "or a zero-distance control. The two task IDs encode identical bottle-in-bowl scene files and "
              "different official initial states. The methods see calibrated cameras. All failures that occurred "
              "before the checkpoint count in each denominator.",
              '', '| Recovery | Stationary | Shift assigned | Shift actually applied | Visually retargeted after shift assignment | Midplace map fused after shift assignment |',
              '|---|---:|---:|---:|---:|---:|']
    labels = ['Original waypoint, direct transit', 'Visual retarget, direct transit',
              'Visual retarget, cached map', 'Visual retarget, refreshed map']
    for arm, label in zip(DYNAMIC, labels):
        stationary = f'dynamic/static/{arm}'
        moving = f'dynamic/moving/{arm}'
        m = scores[moving, '2,6']
        lines.append(f"| {label} | {cell(stationary, '2,6')} | {cell(moving, '2,6')} | "
                     f"{m['physically_shifted']} | {m['visual_retargets']} | {m['actual_midplace_fusions']} |")
    direct_pair = pairs['dynamic/moving/frozen_direct', 'dynamic/moving/retarget_direct', '2,6']
    moved_pair = pairs['dynamic/moving/retarget_cached_map', 'dynamic/moving/retarget_fresh_map', '2,6']
    lines += ['', f"With direct transit, updating the destination from camera observations gained "
              f"**{direct_pair['gains']}** paired successes and lost **{direct_pair['losses']}** on moved-bowl "
              "assignments. [Preselected moving-bowl video](media/moving-t6-s25/comparison.mp4)",
              '', f"On moved-bowl assignments, replacing the cached map with a fresh map gained "
              f"**{moved_pair['gains']}** paired successes and lost **{moved_pair['losses']}**. "
              f"Both arms recorded their initial plan on {moved_pair['both_plans_recorded']} matched starts; "
              f"{moved_pair['exact_plan_text_matches']} had byte-identical plan text. The comparisons pair "
              "official starting states. Each arm ran the planner independently. The moved item serves as the "
              "destination; these runs do not test avoiding an independently moving obstacle. "
              "[Paired gains, losses and plan matches](audit/paired.csv)",
              '']
    shifted = [r for r in episodes if r['shift_y_cm']]
    measured = [r for r in shifted if r['checkpoint_center_edge_margin_m'] is not None]
    out_xy = sum(r['checkpoint_center_edge_margin_m'] < 0 for r in measured)
    final = [r for r in shifted if r['terminal_center_edge_margin_m'] is not None]
    final_away = sum(r['terminal_center_edge_margin_m'] < 0
                     or r['terminal_height_above_table_m'] < r['checkpoint_height_above_table_m'] - .02
                     for r in final)
    lines.append(f"The evaluator measured the requested displacement in **{len(shifted)}** triggered moving "
                 f"episodes. At the instant of movement, the bowl's model origin was outside the table's XY bounds "
                 f"in **{out_xy}/{len(measured)}** recorded geometry checks. At the final frame, its origin "
                 f"was outside the tabletop footprint or more than 2 cm below its checkpoint height in "
                 f"**{final_away}/{len(final)}** checks. We use a relative drop because the bowl origin sits near "
                 "the bottom of the mesh. These endpoint diagnostics cannot detect every transient collision. "
                 "[Group and per-task diagnostics](audit/groups.csv)")
    cached = [r for r in episodes if r['group'] == 'dynamic/moving/retarget_cached_map' and r['shift_y_cm']]
    refreshed = [r for r in episodes if r['group'] == 'dynamic/moving/retarget_fresh_map' and r['shift_y_cm']]
    def overlaps(rows):
        return sum(r['deepest_other_contact_m'] is not None and r['deepest_other_contact_m'] < -.005 for r in rows)
    lines += ['', f"The simulator moves the bowl instantaneously. Immediately afterward, MuJoCo recorded "
              f"more than 5 mm of overlap with a non-table object in **{overlaps(cached)}/{len(cached)}** "
              f"applied shifts with the cached map and **{overlaps(refreshed)}/{len(refreshed)}** with the "
              "refreshed map. Contact resolution can move the objects again during later controls. "
              "The reported success counts include these cases."]
    errors = [r for r in episodes if r['infrastructure_review']]
    if errors:
        lines += ['', f"**Execution errors needing review:** {len(errors)} episodes. The native runner counted "
                  "them in the denominator. See the runner_error column before interpreting success differences."]
    lines += ['', 'All language model requests used the pinned local Qwen server. OpenAI API spend was **$0**. '
              '[Presentation figure (PDF)](media/terminal-success.pdf) · [Preselected recordings](media/README.md)']
    (root / 'README.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--record-resets', action='store_true', help='Read official LIBERO resets from the simulator runtime.')
    parser.add_argument('--reset-manifest', type=Path, help='Use an existing independently generated reset manifest.')
    parser.add_argument('--offset', type=int, default=25)
    parser.add_argument('--trials', type=int, default=25)
    parser.add_argument('--shift-cm', type=float, default=6)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Verify the eight state-0 cluster smoke assignments.')
    args = parser.parse_args()
    if args.record_resets:
        record_resets(args.root)
        return
    if args.smoke:
        args.offset, args.trials = 0, 1
    report, episodes = audit(args.root, args.offset, args.trials, args.shift_cm,
                             args.reset_manifest or args.root / 'official-resets.json', smoke=args.smoke)
    directory = args.root / 'audit'
    directory.mkdir(parents=True, exist_ok=True)
    save_csv(directory / 'episodes.csv', episodes)
    save_csv(directory / 'groups.csv', report['scores'])
    save_csv(directory / 'paired.csv', report['paired'])
    (directory / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"{len(episodes)}/{report['expected_rollouts']} terminal episodes, {len(report['missing'])} missing groups")
    if not report['missing'] and not args.smoke:
        write_report(args.root, report, episodes, args.offset, args.trials, args.shift_cm)
    if args.require_complete and report['missing']:
        parser.exit(1, 'The native evaluation is incomplete. See audit/summary.json.\n')


if __name__ == '__main__':
    main()
