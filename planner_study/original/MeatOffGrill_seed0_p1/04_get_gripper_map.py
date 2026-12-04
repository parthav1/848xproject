# Query: open everywhere except 1cm around the meat
gripper_map = get_empty_gripper_map()
# open everywhere
gripper_map[:, :, :] = 1
# close when 1cm around the meat
meat = parse_query_obj('meat')
set_voxel_by_radius(gripper_map, meat.position, radius_cm=1, value=0)
ret_val = gripper_map
