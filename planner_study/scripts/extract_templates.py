"""Collect, per LMP, the fixed request template (stop, temperature, max_tokens, system, user1, assistant1)
from every E1 v2 program bank, and check it is identical across episodes."""
import json, os, pickle, sys
from pathlib import Path

if len(sys.argv) != 3:
    sys.exit('Usage: extract_templates.py OUTPUT_JSON SOURCE_RUNS_DIR')
out = sys.argv[1]
logs = sorted(Path(sys.argv[2]).glob('20261126_e1v2_s*/*/llm_requests.json'))
if not logs:
    sys.exit(f'No E1 v2 request logs under {sys.argv[2]}')
tmpl = {}
for ep in logs:
    d = os.path.dirname(ep)
    for r in json.load(open(ep)):
        key, val = pickle.load(open(f"{d}/llm_cache/{r['key_sha1']}.pkl", 'rb'))
        m = key['messages']
        t = dict(stop=key['stop'], temperature=key['temperature'], max_tokens=key['max_tokens'],
                 system=m[0]['content'], user1=m[1]['content'], assistant1=m[2]['content'],
                 include_context=m[3]['content'].startswith('objects = ['))
        if r['lmp'] in tmpl:
            assert tmpl[r['lmp']] == t, (r['lmp'], ep)
        else:
            tmpl[r['lmp']] = t
print({k: (v['include_context'], v['max_tokens'], v['stop']) for k, v in tmpl.items()})
json.dump(tmpl, open(out, 'w'), indent=1)
