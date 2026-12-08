# Supplementary local Qwen full replanning

This comparison was added after freezing the six-arm experiment and before starting any Qwen outcomes. It covers every one of the 20 confirmation cases in the frozen task manifest, once with a moving destination and once with a pause. All 40 attempts count, including missed interruptions and failed plans.

We read each original Sol prompt list and initial behavior tree from its archived plan. The native simulator then executes the same pick, lift, disturbance and terminal scoring path. At the interruption the full-replanning callback receives the current image, fresh SAM3 detections, the original instruction and the reported held object. The pinned local Qwen3.8-27B-W4A16 model generates the remaining behavior tree. The local endpoint is the only permitted language-model service for this supplement. A missing plan is retained as an outcome. External API cost is $0.

The original run stored the ordered prompts and detected label keys. Native SAM3 masks are recomputed under the same model revision and procedure. Per-arm pre-interruption action and physical-state hashes will be compared against the six original runs, preserving any mismatches. The official state and original Sol plan are hash-checked per case. Results live in confirm/<suite>-t<ID>/s<state>/<shift-or-pause>/full/episode.json.
