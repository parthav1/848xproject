# Query: a point 10cm to the right of the grill
affordance_map = get_empty_affordance_map()
grill = parse_query_obj('grill')
(min_x, min_y, min_z), (max_x, max_y, max_z) = grill.aabb
center_x, center_y, center_z = grill.position
# 10cm to the right of so we add to y-axis
x = center_x
y = center_y + cm2index(10, 'y')
z = center_z
affordance_map[x, y, z] = 1
ret_val = affordance_map
