# Query: grasp the bottle cap
movable = parse_query_obj('gripper')
affordance_map = get_affordance_map('a point at the center of the bottle cap')
gripper_map = get_gripper_map('open everywhere except 1cm around the bottle cap')
execute(movable, affordance_map=affordance_map, gripper_map=gripper_map)
