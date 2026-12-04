"""<programs_dir>/<instance>/programs.json  ->  <run_dir>/bank/<instance>/llm_cache + <run_dir>/episodes.txt
Every instance runs with the E1 v2 settings (task, seed, paraphrase; no early break; upstream ids), pure replay:
a request whose (lmp, query) the program set lacks raises ReplayCacheMiss (recorded as the episode's error)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import bank_lib as B
W = '/fs/gamma-projects/FFD3D/Junhui/final_sprint_20261204/exp2_planner'
progdir, run = sys.argv[1], sys.argv[2]
os.makedirs(f'{run}/bank')
lines = [f'# exp2 planner arm: programs from {os.path.abspath(progdir)}; CPU pure replay']
for inst in json.load(open(f'{W}/instances.json')):
    ti = json.load(open(f"{W}/prompts/{inst['name']}/task_input.json"))
    progs = json.load(open(f"{progdir}/{inst['name']}/programs.json"))
    bank = f"{run}/bank/{inst['name']}"
    n = B.write_cache(progs, ti['objects'], f'{bank}/llm_cache')
    print(inst['name'], len(progs), 'programs', n, 'cache entries')
    lines.append(f"{inst['name']}|--task {ti['task']} --seed {ti['seed']} --paraphrase {ti['paraphrase']} --replay {bank}")
open(f'{run}.episodes.txt', 'w').write('\n'.join(lines) + '\n')
