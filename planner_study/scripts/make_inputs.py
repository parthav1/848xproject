"""Freeze planner inputs (prompts/<inst>/) and original programs (original/<inst>/programs.json) for the 12 instances."""
import json, os, glob, sys
sys.path.insert(0, os.path.dirname(__file__))
import bank_lib as B
W = '/fs/gamma-projects/FFD3D/Junhui/final_sprint_20261204/exp2_planner'
INST = json.load(open(f'{W}/instances.json'))
LMPS = ['plan_ui', 'composer_ui', 'parse_query_obj', 'get_affordance_map', 'get_avoidance_map',
        'get_rotation_map', 'get_velocity_map', 'get_gripper_map']
for inst in INST:
    ep = inst['source_episode']
    res = json.load(open(f'{ep}/result.json'))
    objects, progs = B.read_episode(ep)
    plan = [p for p in progs if p['lmp'] == 'plan_ui']
    assert len(plan) == 1 and plan[0]['query'] == res['instruction'], (inst['name'], plan, res['instruction'])
    pd = f"{W}/prompts/{inst['name']}"; os.makedirs(pd, exist_ok=True)
    json.dump(dict(instance=inst['name'], task=res['task'], seed=res['seed'], paraphrase=res['paraphrase'],
                   instruction=res['instruction'], objects=objects,
                   planner_query=f"objects = {objects}\n# Query: {res['instruction']}."), open(f'{pd}/task_input.json', 'w'), indent=1)
    for lmp in LMPS:
        q = res['instruction'] if lmp == 'plan_ui' else '<QUERY>'
        key = B.request(lmp, q, objects)
        txt = (f"# LMP {lmp}: exact chat request (model label {key['model']}, temperature {key['temperature']}, "
               f"max_tokens {key['max_tokens']}, stop {key['stop']})\n"
               + ('' if lmp == 'plan_ui' else "# <QUERY> = the string argument the calling code passes to this LMP.\n"))
        for m in key['messages']:
            txt += f"\n===== {m['role']} =====\n{m['content']}\n"
        open(f'{pd}/{lmp}.txt', 'w').write(txt)
    od = f"{W}/original/{inst['name']}"; os.makedirs(od, exist_ok=True)
    json.dump(progs, open(f'{od}/programs.json', 'w'), indent=1)
    for i, p in enumerate(progs):
        open(f"{od}/{i:02d}_{p['lmp']}.py", 'w').write(f"# Query: {p['query']}\n{p['code']}\n")
    print(inst['name'], res['instruction'], objects, len(progs))
