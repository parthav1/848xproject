# Query: a point at the center of the umbrella
affordance_map = get_empty_affordance_map()
umbrella = parse_query_obj('umbrella')
x, y, z = umbrella.position
affordance_map[x, y, z] = 1
ret_val = affordance_map
