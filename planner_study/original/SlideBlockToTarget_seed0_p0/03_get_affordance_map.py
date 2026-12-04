# Query: a point towards the target
affordance_map = get_empty_affordance_map()
target = parse_query_obj('target')
# Assuming target has a position attribute
x, y, z = target.position
affordance_map[x, y, z] = 1
ret_val = affordance_map
