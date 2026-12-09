"""<programs_dir>/<instance>/programs.json  ->  <run_dir>/bank/<instance>/llm_cache + <run_dir>.episodes.txt
Every instance runs with the E1 v2 settings (task, seed, paraphrase; no early break; upstream ids), pure replay:
a request whose (lmp, query) the program set lacks raises ReplayCacheMiss (recorded as the episode's error)."""
import json
import shlex
import sys
from pathlib import Path

import bank_lib as B

W = Path(__file__).resolve().parents[1]
progdir, run = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
if run.exists() and any(run.iterdir()):
    sys.exit(f'Choose an empty run directory: {run}')
episode_list = Path(f'{run}.episodes.txt')
if episode_list.exists():
    sys.exit(f'An episode list already exists: {episode_list}')
(run / 'bank').mkdir(parents=True)
lines = [f'# exp2 planner arm: programs from {progdir}; CPU pure replay']
for inst in json.load(open(f'{W}/instances.json')):
    ti = json.load(open(f"{W}/prompts/{inst['name']}/task_input.json"))
    progs = json.load(open(f"{progdir}/{inst['name']}/programs.json"))
    bank = f"{run}/bank/{inst['name']}"
    n = B.write_cache(progs, ti['objects'], f'{bank}/llm_cache')
    print(inst['name'], len(progs), 'programs', n, 'cache entries')
    lines.append(f"{inst['name']}|--task {ti['task']} --seed {ti['seed']} --paraphrase {ti['paraphrase']} --replay {shlex.quote(bank)}")
episode_list.write_text('\n'.join(lines) + '\n')
