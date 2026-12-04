"""Effect model shared by H1 (runtime monitoring/recovery) and program verification (static checks).

Which effects a VoxPoser sub-task establishes, negates and requires, from instrumentation of its map
semantics, never from the LLM (plan.md H1 step 2, decisions.md 4). The inputs come from evaluating the
sub-task's cached map lambdas on an observation (program_trace.ProgramTrace.dry_run does this).

Effects are tuples: ('holding', X) and ('over', X, Y).
  * gripper movable, gripper commanded closed at the affordance target, gripper open before or on the way,
    affordance reads exactly one object X                  -> establishes holding(X)
  * gripper movable while holding H, affordance target point is over object Y
                                                           -> establishes over(H, Y), requires holding(H)
  * gripper movable, gripper goes from closed to open      -> negates holding(H) for every held H
  * object movable X (pushing), target point over Y        -> establishes over(X, Y)
  * a new over(H, Z) negates an earlier over(H, Y), Y != Z
over(X, Y): X centroid inside Y's xy AABB grown by TAU_POS on each side, and not more than TAU_POS below
Y's AABB bottom (the margin absorbs the 1 cm voxel rounding of a target point on a flat object).
Known limit: over() does not encode height, so a lid resting on its saucepan is already over(lid, saucepan).
"""
TAU_POS = 0.02  # m, change threshold (decisions.md 4)

# Hand-written task goals over the effect vocabulary. Never the RLBench oracle.
GOALS = {
    'TakeLidOffSaucepan': [('holding', 'saucepan_lid')],
    'PutRubbishInBin': [('over', 'rubbish', 'bin')],
    'SlideBlockToTarget': [('over', 'block', 'target')],
    'ReachTarget': [],
    # Added by program verification (2026-11-26). ('not', effect) is a negated literal; verify.py and H1's
    # runtime (recovery.Episode.literal / goal_met) evaluate it; it never makes an effect protected.
    # Umbrella: still held and no longer over the stand (released above the stand it falls back in).
    'TakeUmbrellaOutOfUmbrellaStand': [('holding', 'umbrella'), ('not', ('over', 'umbrella', 'stand'))],
    # Joint / cap conditions are not expressible with holding/over: no goal, only code checks apply.
    'LampOff': [],   # pressing establishes no effect of this vocabulary; needed by recovery.Episode for B1 in E2
    'PushButton': [], 'OpenWineBottle': [],
}
PEPPERS = ['green pepper', 'red pepper', 'yellow pepper']
# Variation-dependent goals (variation = RLBench variation index), in the benchmark object names
# (run_voxposer.py --corrected-object-names, decisions.md 21: MeatOffGrill exposes 'chicken' and 'steak').
GOALS_BY_VARIATION = {
    'MeatOffGrill': [[('not', ('holding', m)), ('not', ('over', m, 'grill'))] for m in ['chicken', 'steak']],
    'TakeOffWeighingScales': [[('not', ('holding', p)), ('not', ('over', p, 'scale'))]
                              + [('not', ('over', p, q)) for q in PEPPERS if q != p] for p in PEPPERS],
}


def goal(task, variation, corrected_object_names):
    """Goal literals of one episode. With upstream names (the E1 bank), MeatOffGrill exposes only 'meat' (= the
    chicken): variation 0 uses 'meat', and the steak of variation 1 is not a scene name (its literals evaluate to None)."""
    if task == 'MeatOffGrill' and not corrected_object_names and variation == 0:
        return [('not', ('holding', 'meat')), ('not', ('over', 'meat', 'grill'))]
    return GOALS_BY_VARIATION[task][variation] if task in GOALS_BY_VARIATION else GOALS[task]


def fmt(effect):
    if effect[0] == 'not':
        return f'not {fmt(effect[1])}'
    return f'{effect[0]}({", ".join(effect[1:])})'


def point_over(p, geo):
    """p (world xyz) is inside geo's xy AABB grown by TAU_POS and not more than TAU_POS below its bottom."""
    lo, hi = geo['aabb_min'], geo['aabb_max']
    return bool(lo[0] - TAU_POS <= p[0] <= hi[0] + TAU_POS and lo[1] - TAU_POS <= p[1] <= hi[1] + TAU_POS
                and p[2] >= lo[2] - TAU_POS)


def execute_effects(state, gripper_movable, movable, targets, target_point, target_geo, gripper_end, opened_on_way):
    """Effects of one execute() call. state = dict(held=set, gripper=0./1., over={X: Y}) is the predicted state
    before the call and is updated in place. targets: non-gripper objects the affordance map read;
    target_point: world xyz of the affordance target (None without affordance); target_geo: geometry of the
    single target (None unless len(targets) == 1). Returns (establishes, negates, requires)."""
    est, neg, req = [], [], []
    single = len(targets) == 1
    if gripper_movable:
        held_before = sorted(state['held'])
        if single and point_over(target_point, target_geo):
            for h in held_before:
                if h == targets[0]:
                    continue
                if h in state['over'] and state['over'][h] != targets[0]:
                    neg.append(('over', h, state['over'][h]))
                est.append(('over', h, targets[0]))
                req.append(('holding', h))
                state['over'][h] = targets[0]
        opened = state['gripper'] == 1 or opened_on_way
        if gripper_end == 0 and opened and single and targets[0] not in state['held']:
            est.append(('holding', targets[0]))
            state['held'].add(targets[0])
        if gripper_end == 1 and state['gripper'] == 0:
            neg.extend(('holding', h) for h in held_before)
            state['held'] = set()
        state['gripper'] = gripper_end
    elif single and point_over(target_point, target_geo):
        if movable in state['over'] and state['over'][movable] != targets[0]:
            neg.append(('over', movable, state['over'][movable]))
        est.append(('over', movable, targets[0]))
        state['over'][movable] = targets[0]
    return est, neg, req


# ---- Reference static check, written by H1 before decisions.md 23; owned by the program-verification
# ---- agent from 2026-11-26. H1's runtime methods do not call it.
def static_undo_check(subtasks, goal):
    """Pre-execution protected-effect check (PLANEX-style causal links over the effects above). subtasks: objects
    with .text, .establishes, .negates, .requires. Returns threats: a sub-task negates an effect established
    earlier that the goal, or a later sub-task (before the effect is re-established), still needs."""
    threats = []
    for k2, sub in enumerate(subtasks):
        for e in sub.negates:
            earlier = [k for k in range(k2) if e in subtasks[k].establishes]
            if not earlier:
                continue
            later = subtasks[k2 + 1:]
            reest = next((i for i, s in enumerate(later) if e in s.establishes), len(later))
            readers = [k2 + 1 + i for i, s in enumerate(later[:reest]) if e in s.requires]
            if (e in goal and reest == len(later)) or readers:
                threats.append(dict(subtask=k2, text=sub.text, effect=e, established_by=earlier[-1],
                                    needed_by='goal' if not readers else readers))
    return threats


def goal_unestablished(subtasks, goal):
    """Goal effects that no sub-task establishes."""
    return [e for e in goal if not any(e in s.establishes for s in subtasks)]
