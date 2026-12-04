"""E1 v2 (upstream ids) vs E1 v2c (--exclusive-object-ids): per task success@first/@end/undo, bank misses, tasks whose
ids changed, changed episodes (flagged if in the 12 known run-to-run nondeterministic episodes, decisions 31)."""
import glob, json, os
from collections import defaultdict
R = '/fs/gamma-projects/FFD3D/Junhui/vox_research/runs'
NONDET = {f'OpenWineBottle_seed{s}_p{p}' for s, p in [(2, 0), (2, 1), (2, 2), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2)]} | \
         {f'TakeUmbrellaOutOfUmbrellaStand_seed3_p{p}' for p in [2, 3, 4, 5]}
def load(pat):
    return {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in glob.glob(f'{R}/{pat}/*/result.json')}
v2, v2c = load('20261126_e1v2_s*'), load('20261126_e1v2c_s*')
rows = defaultdict(lambda: defaultdict(int)); changed = []; ids_changed = set(); misses = []
for n, b in sorted(v2c.items()):
    a = v2[n]; t = b['task']
    if b.get('object_ids') and b['object_ids'] != b['object_ids_upstream']:
        ids_changed.add(t)
    if 'ReplayCacheMiss' in (b.get('error') or ''):
        misses.append(n)
    for tag, r in [('v2', a), ('c', b)]:
        rows[t][tag + 'n'] += 1; rows[t][tag + 'f'] += bool(r['success_ever']); rows[t][tag + 'e'] += bool(r['final_success'])
        rows[t][tag + 'u'] += bool(r['success_ever'] and not r['final_success'])
    if (a['success_ever'], a['final_success'], a['outcome']) != (b['success_ever'], b['final_success'], b['outcome']):
        changed.append((n, (a['success_ever'], a['final_success'], a['outcome']), (b['success_ever'], b['final_success'], b['outcome']),
                        'NONDET' if n in NONDET else '', t in ids_changed, (b.get('error') or '')[:80]))
print(f'{"task":32s} n | v2 first/end/undo | corrected first/end/undo')
for t, v in sorted(rows.items()):
    print(f'{t:32s} {v["cn"]:2d} | {v["v2f"]:3d} {v["v2e"]:3d} {v["v2u"]:3d} | {v["cf"]:3d} {v["ce"]:3d} {v["cu"]:3d}')
print('tasks whose ids changed:', sorted(ids_changed)); print('bank misses:', len(misses), misses[:10])
print(len(changed), 'changed episodes:'); [print('  ', c) for c in changed]
