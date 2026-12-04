# Query: a point at the center of the umbrella handle
affordance_map = get_empty_affordance_map()
umbrella_handle = parse_query_obj('umbrella handle')
x, y, z = umbrella_handle.position
affordance_map[x, y, z] = 1
ret_val = affordance_map
