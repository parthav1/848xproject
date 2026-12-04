# Query: open everywhere except 1cm around the red pepper
gripper_map = get_empty_gripper_map()
# open everywhere
gripper_map[:, :, :] = 1
# close when 1cm around the red pepper
red_pepper = parse_query_obj('red pepper')
set_voxel_by_radius(gripper_map, red_pepper.position, radius_cm=1, value=0)
ret_val = gripper_map
