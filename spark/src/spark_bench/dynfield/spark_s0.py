"""S0: SPARK's own executor, scripted plan, scene diff + event captures + layered recovery, SAM3. Each SAM3 call costs LAT control steps of simulated time."""
import os

import numpy as np

from spark_bench.dynfield import scenes as S
from spark_bench.dynfield.policy import DT, LAT
from spark_bench.fair.config import FairConfig
from spark_bench.fair.execution import run_spark_on_libero_env
from spark_core import sim_detect

assert os.environ['SPARK_NO_ORACLE'] == '1'
_detect = sim_detect.detect_rendered


def spark_episode(env, sid, init, text=None, load=S.load, names=('cream cheese box', 'plate', 'cream cheese')):
    """``text``: SPARK's own LLM planner with the headline flags (run_headline_libero_pro.sh); without it the scripted plan."""
    s, st = load(env, sid, init)
    d, log = env.sim.data._data, []
    step = type(env).step.__get__(env)

    def logged(a):
        log.append(dict(k=len(log), qpos=d.qpos.copy(), phase='spark', true={o: S.truth(env, o) for o in s.pos}))
        return step(a)

    def delayed(*a, **kw):
        out = _detect(*a, **kw)
        for _ in range(LAT):
            env.step(np.zeros(7))
        return out
    env.step, sim_detect.detect_rendered = logged, delayed
    t0, meta = d.time, {}
    llm = dict(no_gemini=True) if text is None else dict(no_bddl_hints=True, adaptive_prompts=True, wrist_verify=True, relation_bind=True)
    cfg = FairConfig(**llm, scene_diff=True, event_captures=True, layered_recovery=True, freshness_steps=1)
    text = text or ('push the cream cheese to the right of the plate' if s.skill == 'push' else f'put the {names[2]} on the plate')
    run_spark_on_libero_env(env, list(names[:2]), text, names[2], 'plate', cfg, trial_meta=meta)
    t = d.time - t0
    del env.step
    sim_detect.detect_rendered = _detect
    st['stop'] = True
    for _ in range(20):
        env.step(np.zeros(7))
    end = {o: S.truth(env, o) for o in s.pos}
    log.append(dict(k=len(log), qpos=d.qpos.copy(), phase='end', true=end))
    return dict(plan=meta.get('bt_yaml'), method='S0', scene=sid, init=init, success=S.success(env, s), done=True, t=round(t, 2), end={o: p.round(3).tolist() for o, p in end.items()},
                phases=[e['type'] for e in meta.get('step_events', [])], retargets=len(meta.get('retarget_events', [])), aborts=[a['reason'] for a in meta.get('scene_aborts', [])],
                grasps=[g['outcome'] for g in meta.get('grasp_outcomes', [])]), log
