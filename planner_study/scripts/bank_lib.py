"""Program bank <-> VoxPoser DiskCache. Rebuilds the exact chat request VoxPoser's LMP sends
(voxposer_src/LMP.py build_prompt + _cached_api_call), so a (lmp, query, code) list becomes an llm_cache/
that run_voxposer.py --replay serves without any LLM."""
import ast, json, pickle, hashlib, os
from pathlib import Path
import yaml
VP = Path(__file__).resolve().parents[2] / 'voxposer' / 'voxposer_src'
CFG = yaml.safe_load(open(f'{VP}/configs/rlbench_config.yaml'))['lmp_config']['lmps']
CFG_NAME = {'plan_ui': 'planner', 'composer_ui': 'composer'}   # request-log name -> config name
SYSTEM = "You are a helpful assistant that pays attention to the user's instructions and writes good python code for operating a robot arm in a tabletop environment."
MODEL = 'Qwen2.5-Coder-14B-Instruct'   # label in the request key; run_voxposer.py --model default


def request(lmp, query, objects, model=MODEL):
    cfg = CFG[CFG_NAME.get(lmp, lmp)]
    prompt = open(f"{VP}/prompts/rlbench/{cfg['prompt_fname']}.txt").read() + '\n'
    if cfg['include_context']:
        prompt += f'\nobjects = {objects}'
    prompt += f"\n{cfg['query_prefix']}{query}{cfg['query_suffix']}"
    # _cached_api_call, chat branch
    new_query = '# Query:' + prompt.split('# Query:')[-1]
    user1 = ''.join(prompt.split('# Query:')[:-1]).strip()
    user1 = f"I would like you to help me write Python code to control a robot arm operating in a tabletop environment. Please complete the code every time when I give you new query. Pay attention to appeared patterns in the given context code. Be thorough and thoughtful in your code. Do not include any import statement. Do not repeat my question. Do not provide any text explanation (comment in code is okay). I will first give you the context of the code below:\n\n```\n{user1}\n```\n\nNote that x is back to front, y is left to right, and z is bottom to up."
    user2 = new_query
    if user1.split('\n')[-4].startswith('objects = ['):
        obj_context = user1.split('\n')[-4]
        user1 = '\n'.join(user1.split('\n')[:-4]) + '\n' + '\n'.join(user1.split('\n')[-3:])
        user2 = obj_context.strip() + '\n' + user2
    return dict(stop=list(cfg['stop']), temperature=cfg['temperature'], model=model, max_tokens=cfg['max_tokens'],
                messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user1},
                          {'role': 'assistant', 'content': 'Got it. I will complete what you give me next.'},
                          {'role': 'user', 'content': user2}])


def clean(code, stop):
    """What a live run would store: server-side stop truncation, then LMP post-processing."""
    for s in stop:
        if s in code:
            code = code[:code.index(s)]
    return code.replace('```', '').replace('python', '').strip()


def write_cache(programs, objects, cache_dir, model=MODEL):
    os.makedirs(cache_dir)
    seen = {}
    for p in programs:
        key = request(p['lmp'], p['query'], objects, model)
        code = clean(p['code'], key['stop'])
        k = json.dumps(key)
        assert seen.get(k, code) == code, f"two different codes for {p['lmp']} {p['query']!r}"
        seen[k] = code
        with open(f"{cache_dir}/{hashlib.sha1(k.encode()).hexdigest()}.pkl", 'wb') as f:
            pickle.dump((key, code), f)
    return len(seen)


def read_episode(ep):
    """Original episode -> (objects, ordered list of {lmp, query, code}) from llm_requests.json + llm_cache."""
    out, objects, done = [], None, set()
    for r in json.load(open(f'{ep}/llm_requests.json')):
        key, val = pickle.load(open(f"{ep}/llm_cache/{r['key_sha1']}.pkl", 'rb'))
        u2 = key['messages'][3]['content']
        if u2.startswith('objects = ['):
            objects = ast.literal_eval(u2.split('\n')[0][len('objects = '):])
        q = u2.split('\n')[-1]
        assert q.startswith('# Query: ') and q.endswith('.'), q
        if r['key_sha1'] in done:
            continue
        done.add(r['key_sha1'])
        out.append(dict(lmp=r['lmp'], query=q[len('# Query: '):-1], code=val))
    return objects, out
