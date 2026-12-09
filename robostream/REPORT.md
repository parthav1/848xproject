# Tracking a block through occlusion

A box covered a stationary red cube for 21 frames in RLBench. RoboStream’s memory recorded when the cube disappeared and reappeared, but returned no coordinates while it was hidden. Looking up the last visible depth estimate returned a position on every hidden frame, with a mean error of 2.83 cm. [Camera frames](rgb_depth_vismask_keyframes.png), [position estimates](red_cube_memory_vs_gt.png)

## Measurements

| Red cube | Current observation | RoboStream memory | Last visible position |
|---|---:|---:|---:|
| Position available during full occlusion | 0/21 | 0/21 | 21/21 |
| Mean error during full occlusion | — | — | 2.83 cm |
| Mean error during partial occlusion | 2.33 cm | 2.33 cm | 2.33 cm |
| Mean error in the first five frames after reappearance | 2.33 cm | 2.33 cm | 2.33 cm |
| Mean error when fully visible | 1.66 cm | 1.66 cm | 1.66 cm |

The last visible mask had six pixels. Its center lay on the exposed edge of the cube, and its estimated uncertainty radius of 1.9 cm missed the true center on every hidden frame. [Metrics](results/metrics.json), [frame-by-frame measurements](results/per_frame.json), [memory events](results/stcm_event_log.json)

## Scene and observations

In the default reset of `cover_bottom_block_with_box`, a script raised the box, lowered it over the cube, and lifted it away. The red cube disappeared in frame 29 and reappeared in frame 50. All three methods saw the same 128 × 128 front-camera image, depth and simulator instance mask. Each visible object’s estimated center was the mean of its masked 3D points. The evaluator used the simulator position to calculate error. [Recording script](record_occlusion.py), [analysis](analyze.py), [reference positions](results/gt_log.json)

In the upstream controller, `_maybe_align_cover_gt_blocks` can replace a measured center with the simulator position. Other helpers add target anchors without visible masks or expose object positions through robot state. The occlusion experiment bypassed those inputs. RoboStream’s `STCMMemory` stored a list of visible objects for each frame and a disappearance event. The last-position method searched the same history for the cube’s last visible coordinates. [Original controller audit](baseline_sprint3/SPRINT3_REPORT.md)

This was one occlusion of a stationary object with a persistent simulator instance ID. Identity was given throughout. Tracking an object that moves while hidden and recognizing it after reappearance would require separate tests.
