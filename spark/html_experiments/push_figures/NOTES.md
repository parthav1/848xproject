# Push servo (ours) vs SPARK open-loop push — verified facts (2026-12-04)

Code: /fs/gamma-projects/FFD3D/Junhui/spark_research/src/spark_bench (read-only). P = libero_pro/primitives/push.py.

## Verified code facts
- Flag: `push_servo = cfg.push_servo` (P:236); config doc fair/config.py:120-123 ("Replaces the disabled simulator-goal poll").
- Oracle poll disabled: `executor._goal_satisfied()` returns False when `SPARK_NO_ORACLE` in (1,true,yes) (libero_pro/executor.py:224-225); `fair/__init__.py:11` sets it to "1" by default; all runs below have `SPARK_NO_ORACLE=1` in resolved_config.json. So `goal_hit` (P:366-368) never fires in Strict.
- Aim g (inherited SPARK heuristic, both arms): source s = detected object `position_3d`; landmark = `target_label` ("stove") detection. Front axis u_f = sign of -robot_base snapped to dominant world axis (_common.py `scene_front_axis`, +x here). First `tgt + 0.36*u_f` (P:34-38), then overwritten by edge anchoring when the landmark mask exists: edge = p95 of mask points projected on u_f + 0.10 m, g = u_f*edge + perp*(dot(tgt, perp)) (P:114-124). Log example servo_f1: tgt_pre=(-0.235,0.207) -> tgt_post=(-0.070,0.207). push_dist = clip(|g-s|, 0.02, 0.50) (P:147); aim_xy = s + dir*push_dist = g (P:188).
- Contact geometry: bd = r(u)+0.04, r(u) = dot(s, u) - p2(dot(mask, u)), >=0.02 (P:190-205); push starts at behind = c - u*bd at contact height z_contact = max(z_p5+0.006, z_p95-0.015) (P:181-184, 306-309).
- Attempt loop: `for attempt in range(4)` (P:299) -> max 4 attempts; loop exits early if |g - c| < 0.02 (P:301-304). Per attempt travel: obj_travel = min(|g-c|, 0.22) (P:356); total = bd + obj_travel + 0.11 (0 margin if push_open_exact) (P:359); EE advanced in seg = 0.025 m steps (P:360-365).
- In-push observation (servo only, P:394): checked when `traveled > bd` and round(traveled/0.025) is even, i.e. at multiples of 5 cm strictly beyond bd. With bd ≈ 0.07-0.09 m for the cream cheese, the first check is at 0.10 m, then 0.15, 0.20,... (matches logs). Also a check at the final capped waypoint only if round(total/0.025) is even (logs show e.g. traveled=0.211).
- Observation p_k = `observe_label_xy(label, ref, top_band=0.015)` (P:395; _common.py:138-163): fresh agentview SAM3 detection of all instances, mask back-projected with fresh depth; keep points with z > max z - 0.015 (top face); xy median; reject instances farther than max_dist = 0.12 m (default) from ref = c + u*max(traveled-bd,0)*0.7; pick nearest to ref; None if no instance passes or mask <= 20 points.
- Stop test: residual r_k = dot(g - p_k, u); stop if p_k not None and r_k <= servo_tol + coast, servo_tol = 0.01 m (P:240, 399-402); coast = 0 unless push_coast (P:238, 419-425; off in all main runs). If p_k is None the push simply continues to the next 5-cm check / to `total` (no stop).
- After each attempt: lift 0.10 m (P:408-411); dead-reckon reckon = c + u*0.7*max(traveled-bd,0) (P:418); servo re-observes at ref=reckon (P:427); if seen, c <- observed xy (P:428-432) and the next attempt re-aims with u = (g-c)/|g-c| (2-D residual, P:301-305); loop ends when |g-c| < 0.02 (final tolerance 2 cm, 2-D) or after 4 attempts.
- If the post-attempt observation is None: falls back to `_refetch_source` (re-detect via fuzzy label, accepted only if within 0.12 m of reckon, P:433-437) else c <- reckon (P:439). This is also exactly SPARK B0's between-attempt update (B0 has push_servo=False, so P:427 yields None).
- End: 40 settle steps (P:446-450). Plate/dish/tray inside-drag branch (P:242-298) is not used for t5 (label "small blue box").

## Formulation (matches code)
g = edge-anchored aim (above); c_0 = initial detected object xy. For attempt j = 0..3:
  if |g - c_j| < 0.02: stop. u_j = (g - c_j)/|g - c_j|; start x_0 = c_j - u_j*bd(u_j).
  EE moves x(s) = x_0 + u_j*s, s = 0.025, 0.05, ..., S_j = bd + min(|g-c_j|, 0.22) + 0.11.
  Ours: at s in {0.05 m multiples} with s > bd: p = observe(); r = dot(g - p, u_j); stop segment if r <= 0.01.
  SPARK B0 (Strict): no in-push test (goal poll returns False) -> always the full S_j (11 cm past the aim plus bd).
  Update: Ours c_{j+1} = observe() (top-face median, nearest within 12 cm of dead-reckon); B0 / ours-on-None: c_{j+1} = refetch if within 12 cm of reckon else reckon = c_j + 0.7*u_j*max(s_end - bd, 0).
Recorded behaviour: B0 overshoots the 8-cm band each attempt and ping-pongs (push_diag/b0 log: a0 end y=0.313, a1 end y=0.095, a2 0.316, a3 0.094); ours stops at the first check with r<=0.01 and occasionally re-aims back (servo_f1 state 1012: a0 r=+0.057,+0.017,-0.026 -> overshoot -> a1 from the far side, stop at r=-0.011).

## Goal region
BDDL `stove_front_region` (target main_table) ranges (-0.09, 0.17, -0.01, 0.25) (third_party/LIBERO-PRO/libero/libero/bddl_files/libero_goal_task/push_the_plate_to_the_front_of_the_stove.bddl). Drawn as world box x∈[-0.09,-0.01], y∈[0.17,0.25] (table xy offset 0: cream-cheese/plate initial positions match their BDDL regions). Empirical check: final cream_cheese_1_main xy inside this box == recorded success flag on 204/204 traced trials (all runs listed below). Not derived from the stove pose; the region is fixed in table coordinates.

## Recomputed numbers (raw goal.json)
- Round 3 t5, held-out states 25-49: B0 (baseline_spark) 1/25 (only state 26); ours 17/25 (fails: 27,28,30,31,34,35,36,49). Note: the ours arm also has `--iou-dedupe` (config diff vs B0: push_servo and iou_dedupe).
- Round 2 push_control, states 15-24 (open = push_open_exact: one exact-length push, no margin, no re-observation): open_lat0 2/10, open_lat4 0/10, servo_lat0 8/10, servo_lat4 9/10 (lat4 = 4 cm lateral offset of first push line).
- Friction x0.3 (round3/phys_push): servo_f0.3 (states 1010-1017) 4/8 + servo_f0.3_b (1018-1025) 5/8 = 9/16; open_f0.3 (1010-1017) 0/8 + open_f0.3_b (1018-1025) 0/8 = 0/16. Fisher exact two-sided p = 0.00082 (reported 0.0008 correct). The earlier "4/8 vs 0/8" is the first batch only (p = 0.077). "open" here is push_open_exact, NOT SPARK B0. servo_f0.3_verbose (1010-1017) repeats servo_f0.3 with identical outcomes 4/8 and is not part of the 16.
- Other: friction x1 servo_f1 7/8 vs open_f1 3/8; x3 servo 5/8 vs open 5/8; coast_f0.3/1/3 4/8, 7/8, 5/8; push_diag b0 0/6, servo 2/6, servo2 5/6 (states 1010-1015).

## Discrepancies / caveats
- Round-3 paired runs were not verbose: the policy's observations p_k are not logged there. Policy observations are shown from round3/phys_push/servo_f1 (verbose, friction x1) state 1012, paired with open_f1 (push_open_exact) on the same state.
- Frames exist only for env.step calls (trace.py:37-38); motion stepped via joint_move has no rows/frames, so "env step" labels are the env clock and frames can skip.
- Friction state 1010: the black bowl is also displaced ~10-14 cm in both arms (sim data); not a factor in the success predicate.
- Camera overlay (push_overlay_*) skipped (time; projection not verified).
