"""E3 episode lists (plan.md Stage 3 E3b). Every episode replays a bank episode; methods that may re-query the LLM
(B2, B4a, B4b, ours, ours_boundary) run with --replay-live-misses on a GPU job (MAX_NUM_SEQS=1, misses are stored
in the episode's llm_cache), B0 / B1 / B3 and the --family-oracle validity episodes need no LLM (CPU job).

Bank r14: Qwen2.5-Coder-14B E1 v2 programs, seeds 0-4 and 100-104, paraphrase s % 5, bank episode
<task>_seed<s % 100>_p<p> (as in E2a). semantic_lid cases replay the semantic_lid bank (live B0 with the lid on the
table and in the object list, runs/20261126_e3_semlid_bank_14b/rub_s<s>_p<p>_semlidN_live), because exposing the
lid changes the prompt (decisions 45).

python stage03/make_e3_suite.py --bank r14 --part cpu|gpu --out suites/e3_r14_cpu.txt
"""
from pathlib import Path

import click

E1V2 = Path('/fs/gamma-projects/FFD3D/Junhui/vox_research/runs')
E1V2_RUNS = {0: '20261126_e1v2_s01', 1: '20261126_e1v2_s01', 2: '20261126_e1v2_s23', 3: '20261126_e1v2_s23',
             4: '20261126_e1v2_s4'}
SEMLID = {'r14': Path('/fs/gamma-projects/FFD3D/Junhui/vox_wt_e2/runs/20261126_e3_semlid_bank_14b')}
FAMILIES = ['slip', 'relevance', 'occlusion', 'semantic_lid']
CPU_METHODS, GPU_METHODS = ['b0', 'b1', 'b3'], ['b2', 'b4a', 'b4b', 'ours', 'ours_boundary']
SEEDS = {'r14': [0, 1, 2, 3, 4, 100, 101, 102, 103, 104]}
TASK = 'PutRubbishInBin'
# coordinator / decisions 42 + 30: every E3 episode (methods and oracle) runs with deterministic planning (seeded,
# count-bounded IK fallback + seeded OMPL) and exclusive object ids; results without them are not pooled
FLAGS = ' --deterministic-planning --exclusive-object-ids'


def source(bank, seed, family):
    p = seed % 5
    if family == 'semantic_lid':
        return SEMLID[bank] / f'rub_s{seed}_p{p}_semlidN_live'
    assert bank == 'r14', bank
    return E1V2 / E1V2_RUNS[seed % 100] / f'{TASK}_seed{seed % 100}_p{p}'


def method_args(m, live):
    if m == 'b0':
        return ''
    return f' --method {m} --map-refresh-waypoints 5' + (' --replay-live-misses' if live else '')


@click.command()
@click.option('--bank', required=True)
@click.option('--part', type=click.Choice(['cpu', 'gpu']), required=True)
@click.option('--families', default=','.join(FAMILIES))
@click.option('--none/--no-none', 'with_none', default=True)
@click.option('--out', required=True, type=click.Path(path_type=Path))
def main(bank, part, families, with_none, out):
    families = families.split(',')
    lines = [f'# E3 {bank} {part} (stage03/make_e3_suite.py)']
    import json
    for seed in SEEDS[bank]:
        p = seed % 5
        fams = list(families)
        if 'semantic_lid' in fams and \
                json.loads((source(bank, seed, 'semantic_lid') / 'result.json').read_text())['outcome'] == 'setup_error':
            print(f'seed {seed}: semantic_lid bank episode is a setup_error (no free table spot for the lid): semantic_lid skipped')
            fams.remove('semantic_lid')
        cases = ([('none', None, None)] if with_none else []) + [(f'{f}{lv}', f, lv) for f in fams for lv in 'AB']
        for case, family, level in cases:
            src = source(bank, seed, family or 'none')
            assert (src / 'result.json').exists(), src
            base = f'--task {TASK} --seed {seed} --paraphrase {p} --replay {src}{FLAGS}'
            fam = '' if family is None else f' --family {family}:{level}'
            methods = CPU_METHODS if part == 'cpu' else GPU_METHODS
            for m in methods:
                lines.append(f'{bank}_s{seed}_p{p}_{case}_{m}|{base}{fam}{method_args(m, part == "gpu")}')
            if part == 'cpu' and family is not None:
                lines.append(f'{bank}_s{seed}_p{p}_{case}_oracle_b0|{base}{fam} --family-oracle')
        if 'semantic_lid' not in fams:
            continue
        if part == 'cpu':   # the semantic_lid bank's own unperturbed level, replayed (B0 / B1 / B3)
            src = source(bank, seed, 'semantic_lid')
            for m in CPU_METHODS:
                lines.append(f'{bank}_s{seed}_p{p}_semantic_lidN_{m}|--task {TASK} --seed {seed} --paraphrase {p} --replay {src}{FLAGS} '
                             f'--family semantic_lid:N{method_args(m, False)}')
        else:
            src = source(bank, seed, 'semantic_lid')
            for m in GPU_METHODS:
                lines.append(f'{bank}_s{seed}_p{p}_semantic_lidN_{m}|--task {TASK} --seed {seed} --paraphrase {p} --replay {src}{FLAGS} '
                             f'--family semantic_lid:N{method_args(m, True)}')
    out.write_text('\n'.join(lines) + '\n')
    print(len(lines) - 1, 'episodes ->', out)


if __name__ == '__main__':
    main()
