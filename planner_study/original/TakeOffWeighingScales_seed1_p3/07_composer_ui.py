# Query: move to the top of the table
movable = parse_query_obj('gripper')
affordance_map = get_affordance_map('a point on the top of the table')
execute(movable, affordance_map=affordance_map)
