"""Plot official terminal outcomes from matched LIBERO-PRO initial states."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


STATIC = {
    'baseline/ours': 'Original placement',
    'placement/geometry': 'Geometry alignment',
    'placement/controlled': 'Geometry + controlled descent',
}
ARMS = ['frozen_direct', 'retarget_direct', 'retarget_cached_map', 'retarget_fresh_map']
ARM_LABELS = ['Frozen target', 'Retarget only', 'Cached map', 'Refreshed map']
COLORS = ['#77848d', '#166d80', '#b7582b']


def read_scores(root: Path, arm: str, tasks: list[int]) -> dict[tuple[int, int], bool]:
    result = {}
    for task in tasks:
        path = root / arm / f'task{task}' / 'goal.json'
        raw = json.loads(path.read_text())
        (detail,) = raw['perturbations']['task']['task_details']
        metas = detail['trial_meta']
        ids = [m['trial'] for m in metas]
        if (raw['suite'] != 'goal' or detail['task_id'] != task or ids != list(range(raw['num_trials']))
                or raw['num_trials'] < 1 or any(type(m['success']) is not bool for m in metas)
                or detail['trials'] != [m['success'] for m in metas]):
            raise ValueError(f'Incomplete native results in {path}')
        if 'error' in detail or any(m.get('error') and 'terminated episode' not in m['error'] for m in metas):
            raise ValueError(f'Unexpected rollout error in {path}')
        for m in metas:
            result[(task, raw['trial_offset'] + m['trial'])] = m['success']
    return result


def bars(ax, groups: list[dict], keys: list[str], series: list[str], header: str) -> None:
    centers = np.arange(len(keys))
    w = 0.7 / len(series)
    for i, label in enumerate(series):
        rows = [g[label] for g in groups]
        success = [sum(items.values()) for items in rows]
        sizes = [len(items) for items in rows]
        x = centers + (i - (len(series) - 1) / 2) * w
        ax.bar(x, np.array(success) / sizes * 100, w * .92, color=COLORS[i], label=label)
        for pos, y, n in zip(x, success, sizes):
            ax.text(pos, y / n * 100 + 3, f'{y}/{n}', ha='center', va='bottom', fontsize=9)
    ax.set(xticks=centers, xticklabels=keys, ylim=(0, 114), ylabel='Terminal success (%)', yticks=[0, 25, 50, 75, 100])
    ax.set_title(header, loc='left', fontsize=13, fontweight='bold', pad=13, color='#173442')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#dbe1e3', linewidth=0.8)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.20), frameon=False, ncol=len(series), fontsize=9)


def render(root: Path) -> None:
    groups_static = [{label: read_scores(root, path, [t]) for path, label in STATIC.items()} for t in [2, 6, 9]]
    condition = {'static': 'Stationary bowl', 'moving': 'Bowl shift assigned'}
    groups_dynamic = [{label: read_scores(root, f'dynamic/{c}/{arm}', [2, 6])
                       for c, label in condition.items()} for arm in ARMS]
    for group in groups_static + groups_dynamic:
        sets = list(group.values())
        if any(m.keys() != sets[0].keys() for m in sets[1:]):
            raise ValueError('Methods have different task/state IDs')
    dyn_keys = groups_dynamic[0]['Stationary bowl'].keys()
    if any(g['Stationary bowl'].keys() != dyn_keys for g in groups_dynamic):
        raise ValueError('Dynamic arms have different task/state IDs')
    out = root / 'media'
    out.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1))
    fig.subplots_adjust(top=.73, bottom=.26, left=.061, right=.99, wspace=.19)
    fig.text(.06, .93, 'Geometry-aware placement and moving destinations', fontsize=19,
             fontweight='bold', color='#173442')
    fig.text(.06, .85, 'LIBERO-PRO Goal  ·  Native terminal success  ·  Matched starting states within each comparison',
             fontsize=11, color='#425863')
    static_labels = ['Bottle in bowl\nTask 2', 'Bottle in bowl\nTask 6', 'Carton on rack\nTask 9']
    bars(axes[0], groups_static, static_labels, list(STATIC.values()), 'Static placement')
    bars(axes[1], groups_dynamic, ARM_LABELS, list(condition.values()), 'Mid-transport checkpoint on tasks 2 and 6')
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'terminal-success.{ext}', dpi=180, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    with (out / 'terminal-success.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['experiment', 'group', 'condition_or_method', 'successes', 'trials'])
        for name, keys, data in [('static', ['task2', 'task6', 'task9'], groups_static),
                                 ('dynamic', ARMS, groups_dynamic)]:
            for key, group in zip(keys, data):
                for arm, scores in group.items():
                    w.writerow([name, key, arm, sum(scores.values()), len(scores)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    render(parser.parse_args().root)
