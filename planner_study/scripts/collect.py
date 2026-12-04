"""One row per instance: success@end, success_ever, undo, outcome, error, steps, LLM requests served/missed."""
import json, os, sys
W = '/fs/gamma-projects/FFD3D/Junhui/final_sprint_20261204/exp2_planner'
run = sys.argv[1]
rows = []
for inst in json.load(open(f'{W}/instances.json')):
    d = f"{run}/{inst['name']}"
    r = json.load(open(f'{d}/result.json')) if os.path.exists(f'{d}/result.json') else {}
    req = json.load(open(f'{d}/llm_requests.json')) if os.path.exists(f'{d}/llm_requests.json') else []
    rows.append(dict(instance=inst['name'], e1v2_success=inst['e1v2_final_success'], success=r.get('final_success'),
                     success_ever=r.get('success_ever'), undo=r.get('undo'), outcome=r.get('outcome'), status=r.get('status'),
                     error=(r.get('error') or '')[:200], steps=r.get('trajectory_states'), sim_time_s=r.get('sim_time_s'),
                     subtasks=len(r.get('subtasks', [])), requests=len(req), misses=sum(not q['cached'] for q in req)))
for x in rows:
    print('\t'.join(str(x[k]) for k in x))
print('success@end', sum(bool(x['success']) for x in rows), '/', len(rows))
json.dump(rows, open(f'{run}/exp2_results.json', 'w'), indent=1)
