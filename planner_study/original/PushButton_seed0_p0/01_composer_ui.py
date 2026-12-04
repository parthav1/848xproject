# Query: push the teal button
movable = parse_query_obj('teal button')
affordance_map = get_affordance_map('a point 10cm into the teal button')
execute(movable, affordance_map=affordance_map)
