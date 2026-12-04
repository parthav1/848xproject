# Grounding bug on LIBERO-PRO goal task 0: verified facts (2026-12-04)

## Code (spark_research, read-only; line numbers from this date)
- `src/spark_bench/fair/execution.py:417-420`: planning frame = agentview after one zero-action step, flipped (`rgb_raw[::-1]`), then `select_prompts(...)`, recorded as `trial_meta['selected_prompts']`.
- `src/spark_bench/run_libero_pro.py:76-91`: trial reset = `env.seed(idx); env.reset(); env.set_init_state(init_states[idx]); 10 x env.step(0)`, with idx = trial + trial_offset.
- `prompts.py:188` -> `_adaptive_variants`: VLM variants per concept, then `_score_variants` (prompts.py:92-143) and `_dedupe_chosen` (prompts.py:81-82).
- `prompts.py:116,140-141`: the concept name is tried first; if it gives a SAM3 mask, the loop breaks, so VLM variants are never used for that concept.
- `prompts.py:129-135`: score = card_mult (1 / 0.6 / 0.1 for 1 / 2 / >2 masks) x max conf; best mask = argmax score; centroid = mean pixel of the best mask.
- `prompts.py:146-147`: `_dedupe_chosen(chosen, instruction, iou_min=None, px_tol=30.0)`.
- `prompts.py:159-161`: original rule: duplicates if the centroid distance is < 30 px (`np.hypot(...) < px_tol`).
- `prompts.py:162-164`: `--iou-dedupe` rule: duplicates if mask IoU >= iou_min. `prompts.py:82` passes `iou_min=0.5` when `cfg.iou_dedupe`, else None. `config.py:45` `iou_dedupe: bool = False`.
- `prompts.py:174-175`: of two duplicates, keep (named-in-instruction, score) max. "bottom drawer" and "drawer" are in the instruction; "drawer handle" and "bottom drawer handle" are not.

## Correction to the brief
The phrase the centroid rule drops in the failed episodes is **"drawer handle"**, and also "bottom drawer handle". Ours keeps "drawer handle" (logged `['drawer handle','bottom drawer','drawer']`), and the drawer primitive binds `drawer handle` (step_events label). It does not keep "bottom drawer handle": under the IoU rule, "drawer handle" vs "bottom drawer handle" has IoU 0.99 (same handle mask), so they merge and "drawer handle" wins on score (0.075 > 0.062).
Order of merges under the centroid rule (concept order = goal.json prompts `['bottom drawer handle','bottom drawer','drawer handle','drawer']`):
1. "bottom drawer" is 22 px from "bottom drawer handle". It is named, so it replaces the handle phrase.
2. "drawer handle" is 22 px from "bottom drawer". It is not named, so it is dropped.
3. Result: `['bottom drawer','drawer']`.

## Probe (real run)
- Script: `tools/probe_dedupe.py`, run as Slurm job 8723757 (RTX A5000, tron57). The original runs used RTX A6000 (tron04/05, gammagpu12).
- Reset is identical to the evaluator's, and SAM3 is the policy's own `get_sam3()`.
- Scoring calls the policy's `_score_variants` with `{concept: []}`. The VLM variants were never logged (run.log has no "adaptive variants" lines because verbose was off). All four concept names fired in all four states, so per prompts.py:140-141 the variants could not have changed the choice.
- Dedupe calls the policy's `_dedupe_chosen` with `iou_min=None` and with `iou_min=0.5`.
- The anchors come from the policy's `detect_scene` on the kept prompts.
- SAM3 was run twice per state, and the two runs gave identical masks.

| state | source episodes | dist("bottom drawer","drawer handle") px | IoU | centroid rule keeps | IoU rule keeps | match to logged selected_prompts |
|---|---|---|---|---|---|---|
| 33 | round3 B0 trial 8 FAIL / ours trial 8 OK | 22.16 | 0.0000 | [bottom drawer, drawer] | [drawer handle, bottom drawer, drawer] | both MATCH |
| 0 | sprint16_official b0 trial 0 FAIL / iou trial 0 OK | 21.82 | 0.0008 | same | same | both MATCH |
| 45 | round3 trial 20 | 21.34 | 0.0000 | same | same | both MATCH |
| 49 | round3 trial 24 | 21.80 | 0.0004 | same | same | both MATCH |

- Mask sizes, state 33: "bottom drawer" 1890 px (score 0.013), "drawer handle" 581 px (0.075), "bottom drawer handle" 584 px (0.062), "drawer" 35204 px (0.020).
- The 3D anchors from `detect_scene` agree with the logged `final_binding` to within 0.2 mm in every state and both arms. Example, state 33:
  - B0 binds "bottom drawer" at (0.098, -0.170, 1.058), the drawer-face region.
  - Ours binds "drawer handle" at (0.051, -0.146, 0.954), the lowest of 3 handle instances (others at z 1.022 and 1.098).
- Terminal cabinet joints (analysis only; < 0 means open):
  - B0, both state 33 and state 0: top -0.159, bottom 0. The top drawer was opened.
  - Ours, state 33: bottom -0.149.
  - iou, state 0: bottom -0.145.
- No mismatches found.

## Caveats
- The probe ran on an A5000, not the A6000 of the original runs. The results still match exactly: same kept phrases, and bindings within 0.2 mm.
- Round-3 "ours" also has `--push-servo`. The sprint16 `iou` arm is the clean single-flag ablation.
- Round-3 B0 failures at states 30, 40 and 47 (logged `['drawer']`) are a different merge pattern and are not shown here.
