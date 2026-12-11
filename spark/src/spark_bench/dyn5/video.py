"""python -m spark_bench.dyn5.video OUTDIR   Final runs of dyn5 (true positions, 0.35 s late), replayed in real time, side by side."""
import json
import os
import subprocess
import sys

import numpy as np
import pickle
from PIL import Image, ImageDraw, ImageFont

from spark_bench.dyn3 import scenes as T
from spark_bench.dynfield import scenes as S

W, H, END = 480, 360, 400
font, latin = ImageFont.truetype('/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf', 18), ImageFont.load_default(17)
DIR = {'L': 'LNONEONE', 'NONE': 'LNONEONE', 'ONE': 'LNONEONE', 'OURS': 'OURSg', '-g': 'OURSg', '-c': 'cp', '-p': 'cp', 'MEM': 'MEM'}
NAME = {'L': '匀速', 'NONE': '无原因', 'ONE': '单一未来', 'OURS': '统一方法', '-g': '去掉重力', '-c': '去掉碰撞', 'MEM': '先看一球'}
VIDEOS = {
    'push_bump': [(q, 19, 201, '牛奶推盘子，推盒子到盘边') for q in ('L', '-c', 'ONE', 'OURS')],
    'lanes': [(q, s, 200, t) for s, t in ((21, '传送带转角'), (26, '岔路')) for q in ('L', 'OURS')] + [(q, 22, 200, '盘子会加速：等待的代价') for q in ('ONE', 'OURS')],
    'ball': [(q, 'ramp_cushion', 200, '斜坡到软垫：手挡了路') for q in ('-g', 'OURS')] + [(q, 'block_.4', 208, '快球撞木块') for q in ('OURS', 'MEM')],
}


def write(g, x, y, text):
    for c in text:
        f = latin if c.isascii() else font
        g.text((x, y), c, fill=(255, 255, 255), font=f)
        x += g.textlength(c, font=f)


def clip(env, log, title, ok):
    m, d, out = env.sim.model._model, env.sim.data._data, []
    for k, a in enumerate(log[:END]):
        d.qpos[:] = a['qpos']
        if 'mocap' in a:
            d.mocap_pos[:], d.mocap_quat[:] = a['mocap']
        S.mujoco.mj_forward(m, d)
        im = Image.fromarray(env.sim.render(width=W, height=H, camera_name='agentview')[::-1])
        g = ImageDraw.Draw(im)
        g.rectangle([0, 0, W, 26], fill=(0, 0, 0))
        write(g, 6, 2, f'{title}  {k * .05:.1f}s')
        out.append(np.asarray(im))
    im = Image.fromarray(out[-1].copy())
    g = ImageDraw.Draw(im)
    g.rectangle([0, H - 30, W, H], fill=(0, 120, 0) if ok else (170, 0, 0))
    write(g, 6, H - 27, '成功' if ok else '失败')
    return out[:-1] + [np.asarray(im)]


def save(path, clips, cols):
    n = max(map(len, clips)) + 30
    f = [[c[min(t, len(c) - 1)] for c in clips] for t in range(n)]
    f = [np.concatenate([np.concatenate(x[i:i + cols], 1) for i in range(0, len(x), cols)]) for x in f]
    h, w = f[0].shape[:2]
    subprocess.run(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r 20 -i - -c:v libx264 -pix_fmt yuv420p -crf 26 -movflags +faststart {path}'.split(), input=b''.join(x.tobytes() for x in f), check=True)


VIDEOS6 = {                                                       # dyn6: the same runs with the faster arm (0.5 m/s), states 300-319
    'fast_ball': [(q, 'block_.3', 300, '快球撞木块，手快') for q in ('L', 'OURS')] + [(q, 'ramp', 305, '斜坡，手快') for q in ('L', 'OURS')],
    'fast_toss': [(q, 'toss', 300, '上抛，手快') for q in ('L', 'OURS')],
}
DIR6 = {'L': 'fast_LONE', 'ONE': 'fast_LONE', 'OURS': 'fast_OURSOURS2', 'OURS2': 'fast_OURSOURS2'}


if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    env = T.make_env(True)
    six = len(sys.argv) > 2
    for name, rows in (VIDEOS6 if six else VIDEOS).items():
        clips = []
        for q, s, i, t in rows:
            d = f'runs/dyn6/final_{DIR6[q]}' if six else f'runs/dyn5/final_{DIR[q]}'
            ok = [r['success'] for r in json.load(open(f'{d}/results.json')) if (r['method'], r['scene'], r['init']) == (q, s, i)][0]
            clips.append(clip(env, pickle.load(open(f'{d}/{q}_{s}_{i}.pkl', 'rb')), f'{t}  {NAME[q]}', ok))
        save(f'{out}/{name}.mp4', clips, 2 if len(clips) <= 4 else 3)
