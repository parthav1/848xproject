# Query: open everywhere except 1cm around the button with the teal base
gripper_map = get_empty_gripper_map()
# open everywhere
gripper_map[:, :, :] = 1
# close when 1cm around the button with the teal base
teal_button = parse_query_obj('button with the teal base')
set_voxel_by_radius(gripper_map, teal_button.position, radius_cm=1, value=0)
ret_val = gripper_map
