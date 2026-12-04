# Query: open everywhere except 1cm around the bottle cap
gripper_map = get_empty_gripper_map()
# open everywhere
gripper_map[:, :, :] = 1
# close when 1cm around the bottle cap
bottle_cap = parse_query_obj('bottle cap')
set_voxel_by_radius(gripper_map, bottle_cap.position, radius_cm=1, value=0)
ret_val = gripper_map
