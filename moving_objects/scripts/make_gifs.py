"""Slide GIFs from the recorded videos (SPARK top left, L top right, ONE bottom left, MANY bottom right).
Each GIF runs from t0 until L, ONE and MANY have all ended, at 2x or real speed (10 fps), then holds 2 s; in the hold the SPARK
quadrant shows SPARK's own last frame (the videos cut SPARK at 30 s, it never finishes earlier).
Q2: belt corner (21). Q3: misleading lead (32), speed-up (22), ball to a block at 0.3 m/s (block_.3), ramp.   python make_gifs.py"""
import os, subprocess, tempfile
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {'21': ('q2_belt_corner', 3.5, 13.6, 2), '32': ('q3_misleading_lead', 3.5, 9.9, 2), '22': ('q3_speed_up', 3.5, 14.55, 2),
         'block_.3': ('q3_block_0.3', 0, 6.65, 1), 'ramp': ('q3_ramp', 0, 3.3, 1)}     # video: (gif name, start s, end s = last of L/ONE/MANY, speed)
for s, (name, t0, t1, sp) in CASES.items():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', f'{HERE}/../videos/{s}.mp4', f'{tmp}/%04d.png'], check=True)
        n = len(os.listdir(tmp))
        fr = lambda i: Image.open(f'{tmp}/{i + 1:04d}.png').convert('RGB')   # frame i, 0.05 s each
        q = lambda im: np.asarray(im)[30:360, :480].astype(int)                # SPARK quadrant without its clock
        final = q(fr(n - 1))
        spark_end = next(i for i in range(n) if np.abs(q(fr(i)) - final).mean() < 1)
        a, b = round(t0 / .05), min(round(t1 / .05) + 2, n - 1)
        frames = [fr(i) for i in range(a, b + 1, 2 * sp)]
        last = fr(b)
        last.paste(fr(spark_end).crop((0, 0, 480, 360)), (0, 0))
        frames += [last] * 20
        os.makedirs(f'{tmp}/out')
        for i, f in enumerate(frames):
            f.resize((800, 600), Image.LANCZOS).save(f'{tmp}/out/{i:03d}.png')
        out = f'{HERE}/../slides/{name}.gif'
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', '10', '-i', f'{tmp}/out/%03d.png', '-vf',
                        'split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4', '-loop', '0', out], check=True)
        print(name, len(frames), 'frames', f'SPARK ends at {spark_end * .05:.1f} s', os.path.getsize(out) // 1000, 'kB')
