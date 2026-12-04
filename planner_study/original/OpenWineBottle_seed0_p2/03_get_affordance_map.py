# Query: a point at the center of the bottle cap
affordance_map = get_empty_affordance_map()
bottle_cap = parse_query_obj('bottle cap')
x, y, z = bottle_cap.position
affordance_map[x, y, z] = 1
ret_val = affordance_map
