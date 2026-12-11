# PLAN (written 2026-12-08 before any method result)
Latency: SAM3 on 3 prompts 0.33 s (A5000, measured). Every method sees an image taken 0.35 s (7 control steps) ago, one image per 0.35 s. Control 20 Hz, hand speed cap 0.26 m/s (OSC limit).
One skill engine (pick, place, push) for all methods; methods differ only in (i) the object state estimate and (ii) the free-space path.

**Split (B).** Observed position x_o(t) of an object = exogenous flow + robot-caused displacement:  x(t+dt) = x(t) + w dt + e(t).
e(t) = non-penetration push-out of the object box by the finger discs (proprioception only), or the hand motion while held. E(t) = sum e.
w = least-squares slope of x_o(t) - E(t) over the last 4 images.  x^(tau) = x_o(t_l) + w (tau - t_l) + E(now) - E(t_l).
Without split (S2, A): same formulas with E = 0. S1: x^ = x_o(t_l), w = 0.
**Field (A).** V(x,t) = min over |dx| <= v_max dt of [dt + c_avoid(x',t+dt) + V(x',t+dt)], V = 0 in the cell of the goal predicted for t; c_avoid = 10 inside the obstacle box predicted for t
(hand box + object box). Grid 2.6 cm x 0.1 s x 3 s. Used when the straight timed path to the predicted goal conflicts; otherwise it equals the point lead. Gives wait / go / around.
Value on the object: pushes servo the residual r = x^_ref + offset - x^_obj, not the hand.

| method | prediction | split | path |
|---|---|---|---|
| S0 | SPARK executor with its scene-diff monitor, SAM3 | | straight |
| S1 | none | no | field on the current snapshot (VoxPoser-like) |
| S2 | constant velocity | no | straight |
| A | constant velocity | no | field V(x,t) |
| B | constant velocity on w | yes | straight |
| AB | constant velocity on w | yes | field V(x,t) |

Predictions: 1 all succeed. 2,3,4 S1 fails (lag ~ v*0.5 s = 2.5-4 cm vs 1.9 cm jaw clearance), S2=A=B succeed: **neither field nor split adds anything there**. 5 S2,B hit the bottle; A,AB wait or go around; S1 may get hit by what it
does not foresee. 6,7 B better than S2 (S2 extrapolates the pushed velocity after the push slows, and lags when it starts). 8 all predictors miss once, B recovers faster because its own failed grasp does not pollute w.
Falsified if: B = S2 on 6,7,8 (split useless); A = S1 on 5 (time in the field useless).
Prior work used: moving-target filter + receding-horizon replanning, arXiv 2406.09039 (theirs: KF tracking and replanning; method text read through a summary); safe-interval wait-and-go planning, SI-RRT arXiv 2412.19567
(theirs: space-time planning with known obstacle motion; same level of reading); exogenous/agent factorisation, FactorWorld 2611.32228 and Exo-process planning 1909.13870 (abstract/snippet only). Ours to test: compiling fixed skills into these, and the analytic split from proprioception.

## Scheme D (added after oracle_v2, from the scene-8 traces)
Observation: with a wrong prediction the hand closes beside the object and knocks it; all predictors lose to the reactive S1 there.
On each image: miss = x_o - predicted x_o. |miss| > 1 cm is an event. Fingers displaced the object since the last image -> my action: keep w, shift the history by miss. Otherwise -> outside event: restart w from the last two images.
Do not close while the newest image contradicts the prediction. Control with the same rule but no split: S2e (every event restarts w). D is falsified if S2e = D. The design has seen init states 0-2, so finalists are also run on new states 3-5.

## After the independent review (oracle_v5), before the final run
The review showed: the stroke baselines were handicapped (no lead for slow-down, release and set-up; wrong contact extent) and reach 6/6 on scene 7 once fixed; no scene puts drift and pushing on the same object. Fixed for all methods: stroke lead,
contact extent TOUCH, release lead, image index off by one, field speed cap. Bnoexo (also froze the plate) is replaced by Bcontact (only the cheese flow is zero).
Supplementary scenes 9 (cheese drifts 4 cm/s across the push) and 10 (against it). Prediction: B > Bcontact (outside flow needed) and B > S2 servo (robot motion must not enter the flow). The split is only a useful METHOD if B also beats the
led open stroke S2trust; if S2trust = B, the split is not needed at this level of difficulty. Finalists on states 0-2 and 3-5; 6-8 are untouched until this run and are the confirmation set.

## Winner after final_0 (states 0-2): L
L = S2trust + field A: every skill is aimed at the state predicted for the time the skill ENDS, and the avoid map covers free motion. Ablations: no lead = S1look; no map = S2trust; map without time = Lsnap. No belief split.
