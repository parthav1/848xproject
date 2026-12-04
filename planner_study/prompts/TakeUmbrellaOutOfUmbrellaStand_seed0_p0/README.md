# TakeUmbrellaOutOfUmbrellaStand_seed0_p0
Instruction: `take umbrella out of umbrella stand`  Objects: `['umbrella', 'stand']`

Call tree (fill top-down; see ../../PLANNER_BRIEF.md):
```
plan_ui(query = "take umbrella out of umbrella stand")                       -> plan_ui.txt
  composer_ui(query = each composer("...") argument)        -> composer_ui.txt
    parse_query_obj / get_affordance_map / get_avoidance_map /
    get_rotation_map / get_velocity_map / get_gripper_map
      (query = each string argument in the generated code)  -> <lmp>.txt
      ... recursively for LMP calls inside those programs (e.g. parse_query_obj inside get_affordance_map)
```
Output: <out_dir>/TakeUmbrellaOutOfUmbrellaStand_seed0_p0/programs.json (list of {"lmp", "query", "code"}).
