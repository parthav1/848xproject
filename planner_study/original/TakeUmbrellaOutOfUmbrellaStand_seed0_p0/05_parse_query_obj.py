# Query: umbrella handle
umbrella = detect('umbrella')
stand = detect('stand')

# Assuming the handle is part of the umbrella and its position can be inferred
handle_position = umbrella.position + np.array([0, 0, 0.1])  # Adjust the offset as needed

# Create a handle object with the inferred position
handle = type('Handle', (object,), {'position': handle_position})()

ret_val = handle
