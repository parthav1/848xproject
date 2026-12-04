# Query: move to 10cm to the right of the grill
movable = parse_query_obj('gripper')
affordance_map = get_affordance_map('a point 10cm to the right of the grill')
execute(movable, affordance_map=affordance_map)
