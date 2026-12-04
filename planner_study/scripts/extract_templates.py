"""Collect, per LMP, the fixed request template (stop, temperature, max_tokens, system, user1, assistant1)
from every E1 v2 program bank, and check it is identical across episodes."""
import json, pickle, glob, os, sys
out = sys.argv[1]
tmpl = {}
for ep in sorted(glob.glob('/fs/gamma-projects/FFD3D/Junhui/vox_research/runs/20261126_e1v2_s*/*/llm_requests.json')):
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
