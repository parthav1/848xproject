# Query: a point at the center of the button with the teal base
affordance_map = get_empty_affordance_map()
teal_button = parse_query_obj('button with the teal base')
x, y, z = teal_button.position
affordance_map[x, y, z] = 1
ret_val = affordance_map
