"""Pre-execution verification and repair of VoxPoser programs (decisions.md 23).

The program is dry-run once on the initial observation with program_trace.ProgramTrace.dry_run: every
planner / composer / value-map code is generated (served from the program bank or the LLM), `execute` and
`reset_to_default_pose` are recorded instead of run, and the movable / affordance / gripper lambdas are
evaluated on the current observation. No motion. `program_facts` turns the trace into a JSON record; every
check is a pure function of that record (offline evaluation reads the records written by `--verify check`).

Checks (one flag = dict(check, subtask, problem); subtask is the index of the responsible sub-task or None):
  syntax   the planner output or any generated code block is not valid Python
  api      static (AST, per generated code block): detect('X') with X not a scene object name or alias; an
           attribute of a name bound to detect()/parse_query_obj() that VoxPoser's Observation does not have
  dry_run  an exception raised by generated code during the dry run (outcome llm_error / unclassified_error
           of eval_taxonomy.classify_exception), before any motion
  undo     effect_model.static_undo_check: a sub-task negates an effect that an earlier one established and
           that the goal (or a later sub-task) still needs (H1's reference check, PLANEX-style threat)
  goal     a goal literal (effect_model.goal) is false in the predicted final state. The predicted state replays
           effect_model.execute_effects call by call (holding) and moves a held object with the end-effector at
           its grasp offset; over(X, Y) is effect_model.point_over at X's predicted position
  ground   (a) the sub-task text names a 'beside' relation (BESIDE) but its target point is over the reference
           object; (b) a pushed (non-gripper) movable gets a target more than PUSH_Z_M above the target object's top
undo / goal / ground need the whole program dry-run (no exception before the last sub-task).
"""
import ast
import re
from types import SimpleNamespace

import numpy as np
from effect_model import execute_effects, fmt, point_over, static_undo_check
from eval_taxonomy import ReplayCacheMiss, classify_exception
from interfaces import EE_ALIAS, TABLE_ALIAS
from program_trace import SubTask, object_geometry
from recovery import failure_query

OBS_KEYS = {'name', 'position', 'aabb', 'normal', 'occupancy_map', '_position_world', '_point_cloud_world'}
BESIDE = re.compile(r'\b(side of|next to|beside|away from|left of|right of|in front of|behind)\b')
PUSH_Z_M = 0.05   # [choice] a pushed object cannot be lifted: target this far above the target top is unreachable
MAX_ROUNDS = 2    # repair / self-refine LLM re-queries per episode (same budget as H1 MAX_REQUERIES)
CHECKS = ['syntax', 'api', 'dry_run', 'undo', 'goal', 'ground']


def _list(x):
    return None if x is None else np.asarray(x, dtype=float).tolist()


# ---------------- dry run -> facts ----------------
def program_facts(trace, env, planner_error, error, failed):
    """failed: index of the sub-task whose dry run raised `error` (None without error)."""
    names = env.get_object_names()
    geometry = {}
    for n in names:
        g = object_geometry(env, n)
        geometry[n] = dict(centroid=_list(g['centroid']), aabb_min=_list(g['aabb_min']), aabb_max=_list(g['aabb_max']),
                           n_points=int(g['n_points']))
    subtasks = []
    for s in trace.subtasks:
        calls = []
        for c in s.calls:
            if c['kind'] == 'reset_to_default_pose':
                calls.append(dict(kind=c['kind']))
            elif 'effect_inputs' in c:   # absent if the dry run raised inside this execute call
                e = c['effect_inputs']
                calls.append(dict(kind=c['kind'], movable=e['movable'], targets=e['targets'], target=_list(e['target']),
                                  gripper_end=e['gripper_end'], opened=e['opened']))
        done = planner_error is None and (failed is None or s.index < failed)   # dry run finished for this sub-task
        subtasks.append(dict(text=s.text, dry_run_done=done, calls=calls,
                             establishes=s.establishes, negates=s.negates, requires=s.requires))
    err = None
    for stage, e in (('planner', planner_error), ('dry_run', error)):
        if e is not None:
            outcome, detail = classify_exception(e)
            err = dict(stage=stage, repr=repr(e), outcome=outcome, detail=detail,
                       subtask=None if stage == 'planner' else failed)
    return dict(objects=names, geometry=geometry, ee0=_list(env.get_ee_pos()), gripper0=float(env.get_last_gripper_action()),
                ee_default=_list(env.init_obs.gripper_pose[:3]), error=err,
                complete=err is None, subtasks=subtasks,
                generated=[dict(lmp=n, code=c, subtask=k) for n, c, k in trace.generated])


def dry_run(trace, env, query, keep):
    """Program = keep + the planner's sub-tasks for `query` (query None: no planner call, the program is `keep`),
    then a dry run of the whole program. Returns facts."""
    trace.generated = []
    planner_error = error = None
    texts = []
    if query is not None:
        try:
            texts = trace.plan(query)
        except (Exception, ReplayCacheMiss) as e:   # SyntaxError etc. in the planner output
            planner_error = e
    trace.set_program([SubTask(i, t) for i, t in enumerate(keep + texts)], reason=f'verify: {query!r}')
    started = []   # sub-task texts whose dry run started: the last one is where an error was raised
    composer = trace.lmps['composer_ui']
    trace.lmps['composer_ui'] = lambda text: (started.append(text), composer(text))[1]
    if planner_error is None:
        try:
            trace.dry_run(0, dict(held=set(), gripper=env.get_last_gripper_action(), ee=env.get_ee_pos().copy(), over={}))
        except (Exception, ReplayCacheMiss) as e:
            error = e
    trace.lmps['composer_ui'] = composer
    return program_facts(trace, env, planner_error, error, None if error is None else len(started) - 1)


# ---------------- checks (pure) ----------------
def check_syntax(facts):
    flags = []
    if facts['error'] is not None and facts['error']['stage'] == 'planner' and facts['error']['repr'].startswith('SyntaxError'):
        flags.append(dict(check='syntax', subtask=None, problem=f'the program is not valid Python ({facts["error"]["repr"]})'))
    for g in facts['generated']:
        try:
            ast.parse(g['code'])
        except SyntaxError as e:
            if g['lmp'] != 'plan_ui':   # the planner case is reported above
                flags.append(dict(check='syntax', subtask=g['subtask'], problem=f'{g["lmp"]} code is not valid Python ({e!r})'))
    return flags


def check_api(facts):
    allowed = set(facts['objects'])
    flags = []
    for g in facts['generated']:
        try:
            tree = ast.parse(g['code'])
        except SyntaxError:
            continue
        bound = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'detect' \
                    and node.args and isinstance(node.args[0], ast.Constant):
                name = node.args[0].value
                if name not in allowed and name.lower() not in EE_ALIAS and name.lower() not in TABLE_ALIAS:
                    flags.append(dict(check='api', subtask=g['subtask'],
                                      problem=f"detect('{name}'): '{name}' is not an object in the scene "
                                              f"(objects: {', '.join(facts['objects'])})"))
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) \
                    and node.value.func.id in ('detect', 'parse_query_obj'):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        bound[t.id] = node.value.func.id
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in bound \
                    and node.attr not in OBS_KEYS:
                flags.append(dict(check='api', subtask=g['subtask'],
                                  problem=f"{node.value.id}.{node.attr}: objects returned by {bound[node.value.id]}() have no "
                                          f"attribute '{node.attr}' (only {', '.join(sorted(k for k in OBS_KEYS if k[0] != '_'))}); "
                                          f"parts such as handles are not separate objects"))
    return flags


def check_dry_run(facts):
    e = facts['error']
    if e is None or e['stage'] != 'dry_run' or e['outcome'] not in ('llm_error', 'unclassified_error'):
        return []
    k = e['subtask']
    return [dict(check='dry_run', subtask=k,
                 problem=f'composer("{facts["subtasks"][k]["text"]}") raises {e["repr"]} in its generated code')]


def _effects(sub):
    return SimpleNamespace(text=sub['text'], establishes=[tuple(e) for e in sub['establishes']],
                           negates=[tuple(e) for e in sub['negates']], requires=[tuple(e) for e in sub['requires']])


def check_undo(facts, goal):
    if not facts['complete']:
        return []
    flags = []
    for t in static_undo_check([_effects(s) for s in facts['subtasks']], [e for e in goal if e[0] != 'not']):
        need = 'the task goal needs it at the end' if t['needed_by'] == 'goal' else \
            'later steps need it: ' + ', '.join(f'composer("{facts["subtasks"][k]["text"]}")' for k in t['needed_by'])
        flags.append(dict(check='undo', subtask=t['subtask'], effect=fmt(t['effect']),
                          problem=f'composer("{t["text"]}") undoes {fmt(t["effect"])}, established by '
                                  f'composer("{facts["subtasks"][t["established_by"]]["text"]}"); {need}'))
    return flags


def predict(facts):
    """Predicted state after each sub-task: list of dict(held=set, pos={object: xyz}). Replays execute_effects
    (the dry run's own rule) call by call; a held object keeps its offset to the end-effector from its grasp."""
    geo = facts['geometry']
    pos = {n: np.array(g['centroid']) for n, g in geo.items() if g['centroid'] is not None}
    state = dict(held=set(), gripper=facts['gripper0'], over={})   # the dry run's initial state
    ee, offset, after = np.array(facts['ee0']), {}, []
    for sub in facts['subtasks']:
        for c in sub['calls']:
            held_before = set(state['held'])
            if c['kind'] == 'reset_to_default_pose':
                ee = np.array(facts['ee_default'])
            else:
                gripper_movable = c['movable'].lower() in EE_ALIAS
                target = None if c['target'] is None else np.array(c['target'])
                single = len(c['targets']) == 1
                execute_effects(state, gripper_movable, c['movable'], c['targets'], target,
                                geo[c['targets'][0]] if single else None, c['gripper_end'], c['opened'])
                if target is not None and gripper_movable:
                    ee = target
                elif target is not None:   # object movable: VoxPoser moves the object itself to the target
                    pos[c['movable']] = target
                    if c['movable'] in held_before:   # carried: the end-effector follows at the grasp offset
                        ee = target - offset[c['movable']]
                for h in state['held'] - held_before:
                    offset[h] = pos[h] - ee
            for h in held_before | state['held']:
                pos[h] = ee + offset[h]
        after.append(dict(held=set(state['held']), pos=dict(pos)))
    return after


def holds(literal, snap, geo):
    """True / False / None (an object of the literal has no geometry, e.g. not exposed in the scene)."""
    if literal[0] == 'not':
        v = holds(literal[1], snap, geo)
        return None if v is None else not v
    if literal[0] == 'holding':
        return literal[1] in snap['held']
    x, y = literal[1], literal[2]
    if x not in snap['pos'] or y not in geo or geo[y]['centroid'] is None:
        return None
    return point_over(snap['pos'][x], geo[y])


def say(literal):
    if literal[0] == 'not':
        e = literal[1]
        return f'the program ends still holding the {e[1]}' if e[0] == 'holding' else f'the {e[1]} ends over the {e[2]}'
    return f'the program does not end holding the {literal[1]}' if literal[0] == 'holding' \
        else f'the {literal[1]} does not end over the {literal[2]}'


def check_goal(facts, goal):
    if not facts['complete'] or not facts['subtasks']:
        return []
    geo = facts['geometry']
    initial = dict(held=set(), pos={n: np.array(g['centroid']) for n, g in geo.items() if g['centroid'] is not None})
    snaps = [initial] + predict(facts)
    flags = []
    for lit in goal:
        values = [holds(lit, s, geo) for s in snaps]
        if values[-1] is not False:
            continue
        # responsible sub-task: the last one after which the literal turned false (None: false from the start)
        k = max((i - 1 for i in range(1, len(values)) if values[i] is False and values[i - 1] is not False), default=None)
        flags.append(dict(check='goal', subtask=k, literal=fmt(lit), problem=f'{say(lit)}, which the task does not allow'
                          + (f' (after composer("{facts["subtasks"][k]["text"]}"))' if k is not None else '')))
    return flags


def check_ground(facts):
    if not facts['complete']:
        return []
    geo, flags = facts['geometry'], []
    for k, sub in enumerate(facts['subtasks']):
        for c in sub['calls']:
            if c['kind'] != 'execute' or c['target'] is None or len(c['targets']) != 1:
                continue
            y = c['targets'][0]
            relation = BESIDE.search(sub['text'].lower())
            if relation and point_over(c['target'], geo[y]):
                flags.append(dict(check='ground', subtask=k,
                                  problem=f'composer("{sub["text"]}") asks for a point {relation.group(1)} the {y}, but its '
                                          f'target point is above the {y} (inside its footprint)'))
            top = geo[y]['aabb_max'][2]
            if c['movable'].lower() not in EE_ALIAS and c['target'][2] > top + PUSH_Z_M:
                flags.append(dict(check='ground', subtask=k,
                                  problem=f'composer("{sub["text"]}") pushes the {c["movable"]} to a point '
                                          f'{100 * (c["target"][2] - top):.0f}cm above the {y}; a pushed object stays on the surface'))
    return flags


def check(facts, goal):
    flags = check_syntax(facts) + check_api(facts) + check_dry_run(facts) + check_undo(facts, goal) \
        + check_goal(facts, goal) + check_ground(facts)
    unique = []   # the same code block is generated again for every repeated LMP call
    for f in flags:
        if f not in unique:
            unique.append(f)
    return unique


# ---------------- verify / repair / self-refine ----------------
def repair_query(instruction, flags, keep, previous):
    """The structured message: H1's failure_query (one format for every re-query), nothing executed yet.
    previous: the sub-tasks the last repair answer wrote (None in the first repair); without it a second round
    would repeat the first query verbatim and get the same (cached, temperature-0) answer."""
    lines = failure_query(instruction, [], [f['problem'] for f in flags], keep).split('\n')
    if previous is not None:
        calls = ', '.join(f'composer("{t}")' for t in previous) if previous else 'nothing'
        lines.insert(-1, f'# Your previous answer {calls} has these problems')
    return '\n'.join(lines)


def selfrefine_query(instruction, facts):
    """Generic self-refine baseline: same planner LMP, shown its own last output, no check output."""
    code = next(g['code'] for g in facts['generated'] if g['lmp'] == 'plan_ui')
    return '\n'.join([instruction, '# Your program:'] + [f'# {line}' for line in code.strip().splitlines()]
                     + ['# Check this program for mistakes and write the corrected composer calls'])


def program_of(facts):
    return [s['text'] for s in facts['subtasks']]


REQUIREMENT = re.compile(r'(not )?(holding|over)\((.*)\)')


def requirement(flag):
    """A flag as a constraint line for the sub-task channel: the violated effect as a requirement."""
    if flag['check'] in ('undo', 'goal'):
        neg, kind, args = REQUIREMENT.fullmatch(flag['effect'] if flag['check'] == 'undo' else flag['literal']).groups()
        objs = args.split(', ')
        if kind == 'holding':
            state = f'the {objs[0]} is {"released" if neg else "still held"}'
        else:
            state = f'the {objs[0]} is {"not " if neg else ""}over the {objs[1]}'
        return f'at the end of the task {state}'
    return f'avoid: {flag["problem"]}'


def subtask_text(text, flags, again):
    """Sub-task channel: the flagged composer query with the violated requirements as comment lines.
    again: this sub-task was already rewritten once and is still flagged (keeps the second query distinct)."""
    base = text.split('\n')[0]
    lines = [base] + [f'# Constraint: {c}' for c in dict.fromkeys(requirement(f) for f in flags)]
    if again:
        lines.append('# Your previous code for this step still violates these constraints')
    return '\n'.join(lines)


def edit_candidates(program):
    """Edit channel (no LLM): drop one sub-task, or insert a sub-task text the program already has (its code is in
    the bank). Order: drops first, then insertions by position."""
    out = [program[:i] + program[i + 1:] for i in range(len(program))]
    out += [program[:j] + [t] + program[j:] for j in range(len(program) + 1) for t in dict.fromkeys(program)]
    return [list(c) for c in dict.fromkeys(tuple(c) for c in out) if c and list(c) != program]


def run(trace, env, instruction, goal, mode, repair_planner_model=None):
    """mode: 'check' / 'abort' (one round); 'repair' (planner re-query on flags, keep the prefix before the earliest
    flagged sub-task); 'selfrefine' (planner re-query with the generic message until the program is unchanged);
    'subtask' (re-query only the composer of the earliest located flagged sub-task, its violated requirements as
    constraints; unlocated flags are not acted on); 'edit' (no LLM: the first single edit of edit_candidates whose
    dry run is complete and unflagged, else the one with the fewest flags if fewer than now).
    At most MAX_ROUNDS re-queries / edits. repair_planner_model (mode 'repair'): the planner re-queries use this model
    (channel iv); the first program and every other LMP keep their model.
    Returns the rounds; the last round's program is the one to execute."""
    query, keep, rounds = instruction, [], []
    for r in range(MAX_ROUNDS + 1):
        facts = dry_run(trace, env, query, keep)
        flags = check(facts, goal)
        rounds.append(dict(query=query, keep=keep, program=program_of(facts), flags=flags, facts=facts))
        if mode in ('check', 'abort') or r == MAX_ROUNDS:
            break
        if mode == 'selfrefine':
            if r > 0 and rounds[-1]['program'] == rounds[-2]['program']:
                break
            keep, query = [], selfrefine_query(instruction, facts)
            continue
        if not flags:
            break
        ks = [f['subtask'] for f in flags if f['subtask'] is not None]
        if mode == 'repair':
            # keep the prefix before the earliest flagged sub-task; flags without a sub-task do not move it
            previous = None if r == 0 else program_of(facts)[len(rounds[-1]['keep']):]
            keep = program_of(facts)[:min(ks)] if ks else []
            query = repair_query(instruction, flags, keep, previous)
            if repair_planner_model is not None:
                trace.lmps['plan_ui']._cfg['model'] = repair_planner_model
        elif mode == 'subtask':
            if not ks or not facts['subtasks']:
                break
            k, program = min(ks), program_of(facts)
            program[k] = subtask_text(program[k], [f for f in flags if f['subtask'] == k], '\n' in program[k])
            keep, query = program, None
        else:
            assert mode == 'edit', mode
            if not facts['subtasks']:   # planner output did not parse: nothing to edit
                break
            best, tried = None, 0
            for candidate in edit_candidates(program_of(facts)):
                tried += 1
                f = dry_run(trace, env, None, candidate)
                n = len(check(f, goal))
                if f['complete'] and (best is None or n < best[1]):
                    best = (candidate, n)
                    if n == 0:
                        break
            rounds[-1]['edit_candidates_tried'] = tried
            if best is None or best[1] >= len(flags):
                break
            keep, query = best[0], None
    return rounds
