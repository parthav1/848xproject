# Planner brief: VoxPoser language-model programs, offline

You replace the language model inside VoxPoser (a robot-arm system that turns an instruction into Python code).
VoxPoser is a hierarchy of language-model programs (LMPs). Each LMP gets a fixed chat prompt plus one query and
answers with Python code only. You act as **every** LMP, for 12 task instances.

## Inputs (the only inputs; do not look anywhere else)
`/fs/gamma-projects/FFD3D/Junhui/final_sprint_20261204/exp2_planner/prompts/<instance>/`
- `task_input.json`: instruction, object list, the exact planner query.
- one file per LMP, `<lmp>.txt`: the exact chat request that LMP receives (system message, user message with the
  in-context examples, assistant acknowledgement, final user message). In every file except `plan_ui.txt` the final
  user message contains `<QUERY>`: the string the calling code passes to that LMP.
- `README.md`: the call tree.

Do not open any other directory (in particular not `original/`, `runs/`, or anything in the vox_research repos).

## LMPs and the call tree
| LMP name (use exactly) | called as (in generated code) | final user message |
|---|---|---|
| `plan_ui` | top level, once | `objects = [...]` newline `# Query: <instruction>.` |
| `composer_ui` | `composer("...")` in planner code | `# Query: <arg>.` |
| `parse_query_obj` | `parse_query_obj('...')` | `objects = [...]` newline `# Query: <arg>.` |
| `get_affordance_map` | `get_affordance_map('...')` | `# Query: <arg>.` |
| `get_avoidance_map` | `get_avoidance_map('...')` | `# Query: <arg>.` |
| `get_rotation_map` | `get_rotation_map('...')` | `# Query: <arg>.` |
| `get_velocity_map` | `get_velocity_map('...')` | `# Query: <arg>.` |
| `get_gripper_map` | `get_gripper_map('...')` | `# Query: <arg>.` |

Procedure per instance:
1. Answer `plan_ui.txt` (its query is complete). The answer is planner code, typically `composer("...")` lines and `# done`.
2. For every `composer("X")` call in that code, answer `composer_ui.txt` with `<QUERY>` = X.
3. For every call `parse_query_obj('Y')`, `get_affordance_map('Y')`, ... in any generated code (composer code and the
   sub-LMP code, e.g. an affordance-map program that calls `parse_query_obj('button')`), answer that LMP's file with
   `<QUERY>` = Y. Recurse until no generated code calls an LMP you have not answered for that exact query string.
4. The same (LMP, query string) pair is asked only once; its answer is reused for every call (temperature 0).

Rules:
- Answer each LMP as a code-completion model would from that LMP's prompt alone: follow the patterns of its in-context
  examples, code only, no imports, no prose (comments in code are fine). Each answer ends where the examples end
  (the planner ends with `# done`).
- Queries passed to LMPs must be **plain string literals** (no f-strings or values computed at run time): the
  replay looks answers up by the exact query string, and a call whose query is not in your output fails the episode.
- Use only functions and names that appear in the prompts. You cannot see the scene, any execution result or any
  feedback; there is a single pass, no retries.

## Output format (exactly)
`<out_dir>/<instance>/programs.json`, a JSON list, one entry per distinct (lmp, query):
```json
[
  {"lmp": "plan_ui", "query": "<instruction exactly as in task_input.json>", "code": "composer(\"...\")\n...\n# done"},
  {"lmp": "composer_ui", "query": "<argument of composer(...)>", "code": "movable = parse_query_obj('gripper')\n..."},
  {"lmp": "parse_query_obj", "query": "gripper", "code": "gripper = detect('gripper')\nret_val = gripper"},
  {"lmp": "get_affordance_map", "query": "<argument>", "code": "..."}
]
```
- `query` = the string without the `# Query: ` prefix and without the trailing `.`; it must equal, character for
  character, the argument in the calling code (for `plan_ui`: the `instruction` field).
- `code` = only the code the LMP returns (no markdown fences).
- Instances (12): see `prompts/` (one directory each).
