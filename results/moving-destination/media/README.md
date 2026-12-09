# Moving-destination recordings

These recordings show native simulator RGB on a shared control-step clock. At an arm's last frame the label displays its official terminal result, and the frame stays on screen until the other arms finish. The destination shift is applied by the evaluator during a brief pause after the transport lift. Some trials never reach that phase.

## Development example

For bottle onto plate, development state 0, the destination moved **9.3 cm**. Resuming the original path left the bottle on the table beside the plate. SPARK's existing monitor, the RGB-D tracker, the two frontier image updates, and the full Sol replan each achieved the task. All six arms issued identical motions up to the interruption. [Before and after the shift](development/libero_goal_task-t8-s0/interruption.png) · [Original path, monitor, tracker and Sol](development/libero_goal_task-t8-s0/comparison.mp4) · [Final frames](development/libero_goal_task-t8-s0/comparison-terminal.png) · [Sol, Astra and full replanning](development/libero_goal_task-t8-s0/frontier.mp4)

## Confirmation examples

The first assigned official state, 25, was recorded for every pair, irrespective of success or whether the arm reached the pause. Each pair has a four-arm comparison video, a three-arm frontier comparison and terminal frames. [All four preselected recordings](confirmation/README.md) · [Moved basket succeeds under recovery](confirmation/libero_object-t1-s25/comparison.mp4) · [Moved plate with a red mug](confirmation/libero_90-t71-s25/comparison.mp4)
