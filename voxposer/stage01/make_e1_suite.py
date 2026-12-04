"""E1 suite (plan.md Stage 1): every RLBench paraphrase of the sampled variation x seeds, from list_paraphrases.py output."""
import json
from pathlib import Path

import click


@click.command()
@click.option('--paraphrases', required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option('--seeds', default='0,1,2,3,4')
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(paraphrases, seeds, out):
    lines = ['# E1: 9 VoxPoser RLBench tasks x all paraphrases of the sampled variation x seeds ' + seeds,
             '# name|run_voxposer.py arguments (endpoint/output added by suite.sbatch)']
    rows = []
    for seed in map(int, seeds.split(',')):
        for path in sorted(paraphrases.glob(f'*_seed{seed}.json')):
            d = json.loads(path.read_text())
            for i, text in enumerate(d['descriptions']):
                rows.append((seed, d['task'], i, f"{d['task']}_seed{seed}_p{i}|--task {d['task']} --seed {seed} --paraphrase {i}  # {text}"))
    # seed-major order: a chunk that stops early still covers every task
    lines += [row[3].split('  #')[0] for row in rows]
    out.write_text('\n'.join(lines) + '\n')
    print(len(rows), 'episodes')


if __name__ == '__main__':
    main()
