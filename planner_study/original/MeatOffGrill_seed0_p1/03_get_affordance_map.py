# Query: a point at the center of the meat
affordance_map = get_empty_affordance_map()
meat = parse_query_obj('meat')
x, y, z = meat.position
affordance_map[x, y, z] = 1
ret_val = affordance_map
