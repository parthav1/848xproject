These fixtures exercise SPARK's LIBERO-PRO planner independently of motion execution. Each manifest records its origin. The driver sends only the instruction, available labels, optionally their observed confidence and 3-D position, and optionally a pre-action image. A valid tree means the planner's YAML parses, its action names pass SPARK's validator, and it references available labels. Task completion requires a separate simulator trial.

`drawer-state0/iou.json` and its sibling image were captured from a fresh reset in Slurm job 8724476. Mask-IoU deduplication kept three phrases. The subsequent detector returned five keypoints, including three distinct handle instances. `offline_drawer_reply.yaml` is a hand-written test of the parser.

To check the driver locally using a complete patched SPARK source tree and its Python dependencies, set `PYTHONPATH` to that tree's `src` and run this command from the project root.

```bash
python spark/scripts/frontier_plan_check.py spark/tests/fixtures/planner/drawer-state0/iou.json \
  --reply-file spark/tests/fixtures/planner/offline_drawer_reply.yaml --output /tmp/spark-drawer-check.json
```

To capture real LIBERO-PRO observations on a GPU configured for SPARK's SAM3, run the following command. Each manifest records the camera image and SAM3 keypoints. Task 0 uses the four concepts from the project's drawer grounding probe. Task 5 uses fixed source and landmark concepts. Concept proposals are fixed for this test to isolate planning. The capture uses the actual policy's mask scoring, deduplication, and subsequent 3-D detection.

```bash
SPARK_NO_ORACLE=1 python spark/scripts/capture_plan_fixture.py \
  --tasks 0 5 --state 0 --output runs/planner-fixture-capture
```
