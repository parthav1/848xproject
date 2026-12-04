# Query: move to 10cm on top of the bottle
movable = parse_query_obj('gripper')
affordance_map = get_affordance_map('a point 10cm above the bottle')
execute(movable, affordance_map=affordance_map)
