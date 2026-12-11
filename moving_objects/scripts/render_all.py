"""Side-by-side real-time videos of the representative cases: SPARK | L | ONE | OURS.   python render.py OUTDIR"""
import json, os, pickle, sys
import numpy as np
from spark_bench.dyn2 import scenes as L
from spark_bench.dyn3 import scenes as T
from spark_bench.dynfield import scenes as S
from PIL import Image, ImageDraw
from spark_bench.dyn5.video import save, write, W, H


def clip(env, log, title, ok, t0=0):
    """dyn5.video.clip with the clock starting at step t0 (SPARK's log starts after the watching)."""
    m, d, out = env.sim.model._model, env.sim.data._data, []
    for k, a in enumerate(log[:END - t0]):
        d.qpos[:] = a['qpos']
        if 'mocap' in a:
            d.mocap_pos[:], d.mocap_quat[:] = a['mocap']
        S.mujoco.mj_forward(m, d)
        im = Image.fromarray(env.sim.render(width=W, height=H, camera_name='agentview')[::-1])
        g = ImageDraw.Draw(im)
        g.rectangle([0, 0, W, 26], fill=(0, 0, 0))
        write(g, 6, 2, f'{title}  {(k + t0) * .05:.1f}s')
        out.append(np.asarray(im))
    im = Image.fromarray(out[-1].copy())
    g = ImageDraw.Draw(im)
    g.rectangle([0, H - 30, W, H], fill=(0, 120, 0) if ok else (170, 0, 0))
    write(g, 6, H - 27, 'Success' if ok else 'Failure')
    return out[:-1] + [np.asarray(im)]

R6 = 'runs'                                       # run outputs, from the repository root
CASES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cases_all.json')))
NAME = {'S0': 'SPARK', 'L': 'L (constant velocity)', 'ONE': 'ONE (one future)', 'OURS': 'MANY (many futures)'}
DIR = {'L': 'final_fast_LONE', 'ONE': 'final_fast_LONE', 'OURS': 'final_fast_OURSOURS2'}
END = 600
SPARK = {(str(r['scene']), r['init']): r['success'] for f in ['spark_table/results.json', *[f'spark_cases/{x}' for x in os.listdir(f'{R6}/spark_cases') if x.startswith('results_')]]
         for r in json.load(open(f'{R6}/{f}'))}


def ok(d, q, s, i):
    return [r['success'] for r in json.load(open(f'{R6}/{d}/results.json')) if (r['method'], str(r['scene']), r['init']) == (q, str(s), i)][0]


out, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
os.makedirs(out, exist_ok=True)
envT, envS, envL = T.make_env(True), S.make_env(True), L.make_env(True)
for c in CASES[part::parts]:
    s, i = c['scene'], c['init']
    clips = []
    logL = pickle.load(open(f'{R6}/final_fast_LONE/L_{s}_{i}.pkl', 'rb'))
    watch = [a for a in logL if a['phase'] == 'watch']
    d = 'spark_table' if os.path.exists(f'{R6}/spark_table/S0_{s}_{i}.pkl') else 'spark_cases'
    log = pickle.load(open(f'{R6}/{d}/S0_{s}_{i}.pkl', 'rb'))
    y = SPARK[str(s), i]
    if isinstance(s, str):                         # ball: the props are mocap bodies, set by the scene's loader
        nm, _, v = s.rpartition('_') if s[-1].isdigit() else (s, 0, .16)
        T.load(envT, nm, i, float(v))
        clips.append(clip(envT, log, NAME['S0'], y))
    elif s in L.LANES:                             # SPARK's log starts after the watching; the watching is the same for every method
        clips.append((clip(envT, watch, NAME['S0'], y)[:-1] if watch else []) + clip(envL, log, NAME['S0'], y, t0=len(watch)))
    else:
        clips.append(clip(envS, log, NAME['S0'], y))
    row = {'SPARK': y}
    for q in ('L', 'ONE', 'OURS'):
        y = ok(DIR[q], q, s, i)
        log = pickle.load(open(f'{R6}/{DIR[q]}/{q}_{s}_{i}.pkl', 'rb'))
        if isinstance(s, str):
            nm, _, v = s.rpartition('_') if s[-1].isdigit() else (s, 0, .16)
            T.load(envT, nm, i, float(v))
        clips.append(clip(envT, log, NAME[q], y)); row[q] = y
    save(f'{out}/{s}.mp4', clips, 2)
    json.dump(dict(scene=s, init=i, ok=row, watch=len(watch) * .05), open(f'{out}/{s}.json', 'w'))
    print(s, row, flush=True)
