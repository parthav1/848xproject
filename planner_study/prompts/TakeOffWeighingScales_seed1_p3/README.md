# TakeOffWeighingScales_seed1_p3
Instruction: `grasp the red pepper and move it to the table top`  Objects: `['scale', 'green pepper', 'red pepper', 'yellow pepper']`

Call tree (fill top-down; see ../../PLANNER_BRIEF.md):
```
plan_ui(query = "grasp the red pepper and move it to the table top")                       -> plan_ui.txt
  composer_ui(query = each composer("...") argument)        -> composer_ui.txt
    parse_query_obj / get_affordance_map / get_avoidance_map /
    get_rotation_map / get_velocity_map / get_gripper_map
      (query = each string argument in the generated code)  -> <lmp>.txt
      ... recursively for LMP calls inside those programs (e.g. parse_query_obj inside get_affordance_map)
```
Output: <out_dir>/TakeOffWeighingScales_seed1_p3/programs.json (list of {"lmp", "query", "code"}).
