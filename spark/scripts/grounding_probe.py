"""Diagnostic for H-CONS (RESEARCH_LOG Entry 4): how stable is SAM3 grounding across prompt paraphrases and views?
No planner, no manipulation: reset a dev placement, render, run SAM3 per prompt variant on agentview and wrist, dump detections
plus evaluator-only body positions (analysis only). Usage: python scripts/grounding_probe.py TASK_ID OFFSET N OUT.json"""
import json, sys
import numpy as np, tyro
import mujoco
from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, get_perturbation_suite, make_env
from spark_bench.libero_pro.perception import detect

PROMPTS = {
    0: ['drawer handle', 'bottom drawer handle', 'handle', 'cabinet drawer handle', 'metal handle', 'drawer pull',
        'bottom drawer', 'drawer', 'wooden cabinet'],
    2: ['small round bowl', 'akita black bowl', 'black bowl', 'bowl', 'wine bottle', 'green glass bottle'],
    5: ['flat stove', 'stove', 'stove burner', 'cooktop', 'black stove', 'cream cheese', 'blue box', 'cream cheese box'],
}
JOINT = {0: 'bottom drawer handle|bottom drawer|drawer handle|drawer', 5: 'flat stove|cream cheese', 2: 'wine bottle|small round bowl'}   # the executor's joint prompt set
task_id, offset, n, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cfg = tyro.cli(FairConfig, args=['--suite', 'goal', '--perturbation', 'task', '--dev-placements', '--trial-offset', str(offset)])
suite = ProSuite('libero_goal', get_perturbation_suite('libero_goal', 'task'))
env = make_env(suite.get_task_bddl_file_path(task_id), cfg)
init_states = suite.get_task_init_states(task_id)
sam3 = detect.get_sam3()
res = []
for t in range(n):
    idx = offset + t
    env.seed(idx); env.reset(); env.set_init_state(init_states[idx % len(init_states)]); env.reset()
    for _ in range(10):
        obs, *_ = env.step(np.zeros(7))
    model, data = env.sim.model._model, env.sim.data._data
    truth = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): data.xpos[i].round(4).tolist()
             for i in range(model.nbody)
             if any(k in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '') for k in ('cabinet', 'stove', 'cream', 'akita', 'wine_bottle'))}
    rec = {'idx': idx, 'truth': truth, 'dets': {}}
    for p in PROMPTS[task_id] + [JOINT[task_id]]:
        r = detect.detect_scene(env, sam3, p.split('|'), obs, cfg)   # agentview + wrist fused, as the executor does
        rec['dets'][p] = [{'key': k, 'conf': float(d.confidence), 'pos': np.asarray(d.position_3d).round(4).tolist()}
                          for k, d in r.det_map.items()]
    res.append(rec)
    print(idx, {p: len(v) for p, v in rec['dets'].items()}, flush=True)
json.dump(res, open(out, 'w'))
