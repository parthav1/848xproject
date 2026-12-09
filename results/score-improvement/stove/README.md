# Camera-guided stove control

The specialist runs for the instruction “Turn off the stove.” It finds a flat, light-colored burner housing in the external RGB-D image, looks beside it for a raised dark fin, and fits the fin's position and orientation. SPARK grasps the fin, turns it clockwise, opens the gripper and withdraws 5 cm. The native evaluator then settles the scene for another 40 controls and reads the benchmark predicate once.

The amount of wrist rotation is the observed fin angle from the stove's off orientation plus a 0.25 radian allowance for slip, with a 0.5 radian minimum and SPARK's original 2.8 radian maximum. The camera saw an almost aligned fin in the development examples. The short turn pressed it against its stop. An idle controller scored 0/12, so the initial visual alignment alone did not satisfy the task.

| Development controller | States | Official successes |
|---|---|---:|
| Idle through the same reset and settle | 0–11 | 0/12 |
| Visual fin + original 2.8 radian spin, followed by release and retreat | 0–4 | 2/5 |
| Push one end of the fin sideways | 0–7 | 0/8 |
| Visual fin + short spin, leaving the jaws closed | 0–7, 12–17 | 14/14 |
| Visual fin + short spin, followed by release and retreat | 0–7 | 8/8 |

Only the release-and-retreat design was carried forward. The specialist uses calibrated camera images, depth and robot state. It does not call a language model. This is an instruction-specific skill for the benchmark stove; its appearance and angle assumptions would need checking on other appliances. [Development trials](development-variants.csv) · [Frozen implementation](../../../spark/src/spark_bench/libero_pro/specialist_stove.py)

The frozen specialist solved **25/25** official states 25–49. The previously reported SPARK variant solved **7/25**, a difference of 18 completed episodes. The evaluator recorded 25 distinct initial-state hashes and an identical policy fingerprint on all 25 trials. The hand released the fin and retreated on each run. The observed starting angle ranged from 0.019 to 0.040 radians from the nominal off direction, and the controller requested its minimum 0.5 radian turn each time. These are benchmarking results for the existing, previously reported split. A separate run of the frozen implementation on development states 0–4 and 12–17 scored 11/11. [Scored official runs](../eval-final) · [Frozen development runs](dev)
