# Query: move to 10cm above the stand
movable = parse_query_obj('gripper')
affordance_map = get_affordance_map('a point 10cm above the stand')
execute(movable, affordance_map=affordance_map)
