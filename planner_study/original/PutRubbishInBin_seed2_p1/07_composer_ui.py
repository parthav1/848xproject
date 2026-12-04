# Query: move to the top of the bin
movable = parse_query_obj('gripper')
affordance_map = get_affordance_map('a point 10cm above the bin')
execute(movable, affordance_map=affordance_map)
