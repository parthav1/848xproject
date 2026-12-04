"""Reproduce SPARK's planning-time prompt dedupe on real LIBERO-PRO goal task0 initial states.
Reset exactly as run_libero_pro.run_trial (seed, reset, set_init_state, 10 zero steps) + the one zero step in
execution.run_spark_on_libero_env, take the agentview frame the policy sees, score phrases with the policy's
_score_variants and dedupe with the policy's _dedupe_chosen (both rules). Usage: python probe_dedupe.py OUT_DIR STATE..."""
import json, sys, itertools
import numpy as np, tyro
from PIL import Image
from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, get_perturbation_suite, make_env
from spark_bench.libero_pro.perception import noise, detect
from spark_bench.libero_pro.perception.prompts import _score_variants, _dedupe_chosen

out, states = sys.argv[1], [int(s) for s in sys.argv[2:]]
INSTR = 'open the bottom drawer of the cabinet'
PROMPTS = ['bottom drawer handle', 'bottom drawer', 'drawer handle', 'drawer']   # goal.json task_details[0].prompts
cfg = tyro.cli(FairConfig, args=['--suite', 'goal', '--perturbation', 'task', '--no-bddl-hints', '--adaptive-prompts'])
suite = ProSuite('libero_goal', get_perturbation_suite('libero_goal', 'task'))
env = make_env(suite.get_task_bddl_file_path(0), cfg)
init_states = suite.get_task_init_states(0)
iou = lambda a, b: float((a & b).sum()) / max(float((a | b).sum()), 1.0)
summary = {}
for idx in states:
    env.seed(idx); env.reset(); env.set_init_state(init_states[idx % len(init_states)])
    for _ in range(10):
        env.step(np.zeros(7))
    obs, _, _, _ = env.step(np.zeros(7))
    rgb = noise.view_obs(obs, cfg).get('agentview_image')[::-1].copy()
    wrist = obs['robot0_eye_in_hand_image'][::-1].copy()
    Image.fromarray(rgb).save(f'{out}/S{idx}_agentview.png'); Image.fromarray(wrist).save(f'{out}/S{idx}_wrist.png')
    # VLM variants are not logged in the runs; with the concept name tried first (prompts.py:116,140-141) the
    # variants only matter for a concept whose own name gets no SAM3 mask -> recorded in 'fired'.
    runs = [_score_variants(rgb, {p: [] for p in PROMPTS}, 3, instruction=INSTR) for _ in range(2)]
    chosen = runs[0]
    repeat_same = all(a[1] == b[1] and ((a[3] is None and b[3] is None) or (a[3] is not None and b[3] is not None and np.array_equal(a[3], b[3])))
                      for a, b in zip(*runs))
    kept_centroid = _dedupe_chosen(chosen, instruction=INSTR, iou_min=None)
    kept_iou = _dedupe_chosen(chosen, instruction=INSTR, iou_min=0.5)
    masks = {v: m for _, v, _, m in chosen if m is not None}
    np.savez_compressed(f'{out}/S{idx}_masks.npz', **{v.replace(' ', '_'): m for v, m in masks.items()})
    pairs = {}
    for (s1, v1, c1, m1), (s2, v2, c2, m2) in itertools.combinations(chosen, 2):
        if m1 is None or m2 is None:
            continue
        pairs[f'{v1} | {v2}'] = {'centroid_dist_px': float(np.hypot(c1[0] - c2[0], c1[1] - c2[1])), 'iou': iou(m1, m2)}
    anchors = {}
    for name, kept in [('centroid', kept_centroid), ('iou', kept_iou)]:
        try:
            cfg._current_instruction = INSTR
            det = detect.detect_scene(env, detect.get_sam3(), kept, obs, cfg)
            anchors[name] = {k: np.asarray(d.position_3d).round(4).tolist() for k, d in det.det_map.items()}
        except Exception as e:
            anchors[name] = {'error': repr(e)[:300]}
    rec = {'state': idx, 'chosen': [{'phrase': v, 'score': s, 'centroid': c, 'mask_px': int(m.sum()) if m is not None else 0}
                                    for s, v, c, m in chosen],
           'sam3_repeat_identical': bool(repeat_same),
           'kept_centroid_rule': kept_centroid, 'kept_iou_rule': kept_iou, 'pairs': pairs, 'detect_scene_det_map': anchors}
    summary[idx] = rec
    print(json.dumps(rec), flush=True)
json.dump(summary, open(f'{out}/probe_results.json', 'w'), indent=1)
