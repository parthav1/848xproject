"""Plot measured channels and evaluator events, without fitting a detector."""
import json
from pathlib import Path

import click
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


@click.command()
@click.argument('root', type=click.Path(exists=True, path_type=Path))
def main(root):
    seeds = sorted(root.glob('seed*'))
    fig, axes = plt.subplots(len(seeds), 2, figsize=(11, 2.5*len(seeds)), squeeze=False)
    for row, directory in enumerate(seeds):
        for case, color in [('maintained', '#26856d'), ('forced_release', '#d05245'), ('maintained_motion', '#426ab3')]:
            rows = json.loads((directory/case/'observations.json').read_text())
            for col, channel in enumerate(['gripper_touch_forces', 'joint_forces']):
                values = np.asarray([r[channel] for r in rows], dtype=float)
                magnitude = np.linalg.norm(values, axis=1)
                reference = np.median(magnitude[:20])
                axes[row, col].plot(magnitude/reference, label=case, color=color, linewidth=1.5)
        for col in range(2):
            axes[row, col].axvline(20, color='gray', linestyle=':', label='event/control onset' if row==0 else None)
            axes[row, col].axhline(0.3, color='black', linestyle='--', linewidth=.8)
            axes[row, col].set(xlabel='Observation index', ylabel=f'{directory.name}\nNormalized force magnitude')
            axes[row, col].grid(alpha=.2)
    axes[0, 0].set_title('Gripper touch forces')
    axes[0, 1].set_title('Joint motor effort')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Held-out simulated attachment experiment: release need not cause a drop', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(root/'sensor_traces.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
