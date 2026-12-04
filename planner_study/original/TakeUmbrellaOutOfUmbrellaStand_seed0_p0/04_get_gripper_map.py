# Query: open everywhere except 1cm around the umbrella handle
gripper_map = get_empty_gripper_map()
# open everywhere
gripper_map[:, :, :] = 1
# close when 1cm around the umbrella handle
umbrella_handle = parse_query_obj('umbrella handle')
set_voxel_by_radius(gripper_map, umbrella_handle.position, radius_cm=1, value=0)
ret_val = gripper_map
