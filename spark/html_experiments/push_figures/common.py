"""Shared loaders for the push media (read-only on spark_research results)."""
import json, re
import numpy as np
R = '/fs/gamma-projects/FFD3D/Junhui/spark_research/results'
# BDDL stove_front_region ranges (x_min, y_min, x_max, y_max), target main_table
# third_party/LIBERO-PRO/libero/libero/bddl_files/libero_goal_task/push_the_plate_to_the_front_of_the_stove.bddl
REGION = (-0.09, 0.17, -0.01, 0.25)
CC = 1  # index of cream_cheese_1_main in info['body_names'] (checked at load)

def goal(run):
    t = json.load(open(f'{R}/{run}/goal.json'))['perturbations']['task']['task_details'][0]
    return t['trial_offset'], t['trials'], t['trial_meta']

def trace(run, state):
    z = np.load(f'{R}/{run}/trace/T{state}.npz')
    rows, info = z['rows'], json.loads(str(z['info']))
    k = info['body_names'].index('cream_cheese_1_main')
    return dict(step=rows[:, 0], ee=rows[:, 1:4], ap=rows[:, 4], cmd=rows[:, 5], note=rows[:, 6],
                cc=rows[:, 12 + 3 * k:15 + 3 * k], info=info)

def verbose_trials(run):
    """Split a verbose run.log into per-trial lists of [push]/[push_servo] events (one tgt_pre line per trial)."""
    trials = []
    for line in open(f'{R}/{run}/run.log'):
        m = re.search(r'tgt_pre=\(([-\d.]+),([-\d.]+)\) tgt_post=\(([-\d.]+),([-\d.]+)\)', line)
        if m:
            v = list(map(float, m.groups())); trials.append(dict(tgt_pre=v[:2], aim=v[2:], attempts=[])); continue
        m = re.search(r'\[push\] a(\d) behind=\(([-\d.]+),([-\d.]+),([-\d.]+)\) reached=\(([-\d.]+),([-\d.]+),([-\d.]+)\) aim=\(([-\d.]+),([-\d.]+)\) rem=([-\d.]+)', line)
        if m:
            g = m.groups(); trials[-1]['attempts'].append(dict(a=int(g[0]), behind=list(map(float, g[1:4])), rem=float(g[9]), checks=[])); continue
        m = re.search(r'\[push_servo\] traveled=([-\d.]+) obs=(None|\[([-\d.]+), ([-\d.]+)\]) rem_obs=(None|[-\d.]+)', line)
        if m:
            g = m.groups()
            trials[-1]['attempts'][-1]['checks'].append(dict(traveled=float(g[0]),
                obs=None if g[1] == 'None' else [float(g[2]), float(g[3])], rem_obs=None if g[4] == 'None' else float(g[4])))
            continue
        m = re.search(r'\[push\] a(\d) end=\(([-\d.]+),([-\d.]+),([-\d.]+)\) traveled=([-\d.]+)/([-\d.]+)', line)
        if m:
            g = m.groups(); trials[-1]['attempts'][-1].update(end=list(map(float, g[1:4])), traveled=float(g[4]), total=float(g[5]))
    return trials

def in_region(xy):
    return REGION[0] <= xy[0] <= REGION[2] and REGION[1] <= xy[1] <= REGION[3]
