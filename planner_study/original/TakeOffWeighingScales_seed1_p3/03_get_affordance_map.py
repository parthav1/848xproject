# Query: a point at the center of the red pepper
affordance_map = get_empty_affordance_map()
red_pepper = parse_query_obj('red pepper')
x, y, z = red_pepper.position
affordance_map[x, y, z] = 1
ret_val = affordance_map
