"""Verification suites over a B0 program bank: one line per bank episode, `--replay <episode>` plus extra
run_voxposer.py arguments (e.g. `--verify check`, or `--verify repair --replay-live-misses`)."""
import json
from pathlib import Path

import click


@click.command()
@click.argument('runs', nargs=-1, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--args', 'extra', required=True, help='Arguments added to every line.')
@click.option('--tasks', default=None, help='Comma-separated task subset.')
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(runs, extra, tasks, out):
    keep = None if tasks is None else set(tasks.split(','))
    lines = [f'# replay of {", ".join(str(r.resolve()) for r in runs)} with: {extra}',
             '# name|run_voxposer.py arguments (endpoint/output added by suite.sbatch)']
    rows = []
    for run in runs:
        for path in sorted(run.glob('*/result.json')):
            r = json.loads(path.read_text())
            if keep is not None and r['task'] not in keep:
                continue
            args = f"--task {r['task']} --seed {r['seed']} --paraphrase {r['paraphrase']}" + (' --corrected-object-names' if r.get('corrected_object_names') else '')
            rows.append((r['seed'], f"{path.parent.name}|{args} --replay {path.parent.resolve()} {extra}"))
    lines += [row for _, row in sorted(rows, key=lambda x: x[0])]   # seed-major: an early stop still covers every task
    out.write_text('\n'.join(lines) + '\n')
    print(len(rows), 'episodes')


if __name__ == '__main__':
    main()
