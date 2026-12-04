# Query: a point at the center of the saucepan_lid
affordance_map = get_empty_affordance_map()
saucepan_lid = parse_query_obj('saucepan_lid')
x, y, z = saucepan_lid.position
affordance_map[x, y, z] = 1
ret_val = affordance_map
