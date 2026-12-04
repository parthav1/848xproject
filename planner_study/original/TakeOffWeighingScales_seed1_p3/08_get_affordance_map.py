# Query: a point on the top of the table
affordance_map = get_empty_affordance_map()
table = parse_query_obj('table')
(min_x, min_y, min_z), (max_x, max_y, max_z) = table.aabb
center_x, center_y, center_z = table.position
# top so z = max_z
x = center_x
y = center_y
z = max_z
affordance_map[x, y, z] = 1
ret_val = affordance_map
