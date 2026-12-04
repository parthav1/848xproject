"""E2a episode lists (plan.md section 7 Stage 2). Every episode replays an E1 program bank episode (no LLM).

Seed s uses paraphrase s % 5 and replays E1 v2 episode <task>_seed<s % 100>_p<p> (decisions 28: E1 v2 = no RLBench
early break; its llm_cache is the E1 bank; the obstacle family reads its trajectory). E1 has seeds 0-4 only; for the
test seeds 100-104 the bank program of the same paraphrase on seed s - 100 is replayed in the new scene; the
cache key has no positions, and a request the bank lacks raises ReplayCacheMiss).

python stage02/make_e2_suite.py --tasks PutRubbishInBin,LampOff --seeds 0,1,2,3,4,100,101,102,103,104 \
    --methods b0,b1 [--oracle] [--families phase,slip] --out suites/e2a_x.txt
"""
from pathlib import Path

import click

E1 = Path('/fs/gamma-projects/FFD3D/Junhui/vox_research/runs')
E1_RUNS = {0: '20261126_e1v2_s01', 1: '20261126_e1v2_s01', 2: '20261126_e1v2_s23', 3: '20261126_e1v2_s23',
           4: '20261126_e1v2_s4'}
METHOD_ARGS = {'b0': '', 'b1': ' --method b1 --map-refresh-waypoints 5'}
# decisions 36: umbrella base programs = the verify agent's repaired programs (replay of the verify_repair bank under
# E1 v2), identical for every method: --verify repair re-runs the cached verification and executes its final program
REPAIRED = Path('/fs/gamma-projects/FFD3D/Junhui/vox_wt_verify/runs/20261126_v2_verify_repair')
SOURCES = {'TakeUmbrellaOutOfUmbrellaStand': (REPAIRED, ' --verify repair', 6)}   # task -> (dir, extra args, paraphrases)


@click.command()
@click.option('--tasks', required=True)
@click.option('--seeds', required=True)
@click.option('--methods', default='b0')
@click.option('--families', default=None, help='default: every family of the task (perturbations.FAMILIES)')
@click.option('--none/--no-none', 'with_none', default=True, help='also the unperturbed episode per seed and method')
@click.option('--oracle', is_flag=True, help='--family-oracle episodes (B0 replay up to the event, then the oracle)')
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(tasks, seeds, methods, families, with_none, oracle, out):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from perturbations import FAMILIES
    lines = [f'# E2a: {tasks} seeds {seeds} methods {methods} oracle={oracle} (stage02/make_e2_suite.py)']
    for task in tasks.split(','):
        names = list(FAMILIES[task]) if families is None else [f for f in families.split(',') if f in FAMILIES[task]]
        for seed in map(int, seeds.split(',')):
            if task in SOURCES:
                root, extra, n_para = SOURCES[task]
            else:
                root, extra, n_para = E1 / E1_RUNS[seed % 100], '', 5
            p = seed % n_para
            source = root / f'{task}_seed{seed % 100}_p{p}'
            assert (source / 'result.json').exists(), source
            base = f'--task {task} --seed {seed} --paraphrase {p} --replay {source}{extra}'
            cases = [(f'{f}{level}', f' --family {f}:{level}') for f in names for level in 'AB']
            if oracle:
                cases = [(c + '_oracle', a + ' --family-oracle') for c, a in cases if FAMILIES[task][c[:-1]][c[-1]]]
                ms = ['b0']
            else:
                cases = ([('none', '')] if with_none else []) + cases
                ms = methods.split(',')
            for case, args in cases:
                for m in ms:
                    lines.append(f'{task}_s{seed}_p{p}_{case}_{m}|{base}{args}{METHOD_ARGS[m]}')
    out.write_text('\n'.join(lines) + '\n')
    print(len(lines) - 1, 'episodes ->', out)


if __name__ == '__main__':
    main()
