# Query: a point 10cm into the teal button
affordance_map = get_empty_affordance_map()
teal_button = parse_query_obj('teal button')
# negative normal because we are moving into the button.
moving_dir = -teal_button.normal
affordance_xyz = teal_button.position + cm2index(10, moving_dir)
affordance_map[affordance_xyz[0], affordance_xyz[1], affordance_xyz[2]] = 1
ret_val = affordance_map
