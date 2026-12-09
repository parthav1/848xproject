"""Static check of a program set: JSON format, and every LMP call in generated code has a string-literal query that
the set answers (else the replay would raise ReplayCacheMiss). No repair."""
import ast, json, sys
from pathlib import Path

W = Path(__file__).resolve().parents[1]
CALL = {'composer': 'composer_ui', 'parse_query_obj': 'parse_query_obj', 'get_affordance_map': 'get_affordance_map',
        'get_avoidance_map': 'get_avoidance_map', 'get_rotation_map': 'get_rotation_map',
        'get_velocity_map': 'get_velocity_map', 'get_gripper_map': 'get_gripper_map'}
out = {}
for inst in json.load(open(f'{W}/instances.json')):
    ti = json.load(open(f"{W}/prompts/{inst['name']}/task_input.json"))
    progs = json.load(open(f"{sys.argv[1]}/{inst['name']}/programs.json"))
    have = {(p['lmp'], p['query']) for p in progs}
    issues = []
    if ('plan_ui', ti['instruction']) not in have:
        issues.append('no plan_ui answer for the exact instruction')
    for p in progs:
        try:
            tree = ast.parse(p['code'])
        except SyntaxError as e:
            issues.append(f"syntax error in {p['lmp']}({p['query']!r}): {e}"); continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in CALL:
                a = n.args[0] if n.args else None
                if not (isinstance(a, ast.Constant) and isinstance(a.value, str)):
                    issues.append(f"non-literal query to {n.func.id} in {p['lmp']}({p['query']!r})")
                elif (CALL[n.func.id], a.value) not in have:
                    issues.append(f"missing answer {CALL[n.func.id]}({a.value!r}) called from {p['lmp']}({p['query']!r})")
    out[inst['name']] = issues
    print(inst['name'], 'VALID' if not issues else issues)
print('valid', sum(not v for v in out.values()), '/', len(out))
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + '\n')
sys.exit(any(out.values()))
