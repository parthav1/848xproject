# Query: close the gripper
movable = parse_query_obj('gripper')
gripper_map = get_gripper_map('close everywhere')
execute(movable, gripper_map=gripper_map)
