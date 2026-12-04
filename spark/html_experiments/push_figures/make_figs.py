"""Build push figures from recorded traces/logs only. Run with the robomme env python."""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont
from common import R, REGION, goal, trace, verbose_trials

OUT = '/fs/gamma-projects/FFD3D/Junhui/project_overview/v2/media_push'
FONT = ImageFont.truetype('/usr/share/fonts/dejavu/DejaVuSans.ttf', 15) if os.path.exists('/usr/share/fonts/dejavu/DejaVuSans.ttf') else ImageFont.load_default()

def frame(run, state, step):
    """agentview half of the saved frame (frames exist every 2 env steps); nearest saved step <= step."""
    d = f'{R}/{run}/trace/T{state}'
    steps = sorted(int(f[:-4]) for f in os.listdir(d) if f.endswith('.jpg'))
    s = max([x for x in steps if x <= step] or [steps[0]])
    img = cv2.imread(f'{d}/{s:05d}.jpg')[:, :, ::-1]
    return Image.fromarray(img[:, :640].copy()), s, steps

def outcome(run, state):
    off, tr, _ = goal(run)
    return bool(tr[state - off])

def label(im, lines):
    im = im.copy(); dr = ImageDraw.Draw(im)
    y = 4
    for t in lines:
        w = dr.textlength(t, font=FONT)
        dr.rectangle([4, y, 10 + w, y + 19], fill=(0, 0, 0))
        dr.text((7, y + 1), t, fill=(255, 255, 255), font=FONT); y += 21
    return im

def keyframes(rows, state, steps, out, title):
    tiles = []
    for name, run in rows:
        ok = outcome(run, state)
        _, _, avail = frame(run, state, 0)
        row = []
        for st in steps + ['final']:
            s = avail[-1] if st == 'final' else st
            im, s_real, _ = frame(run, state, s)
            lines = [f'{name} | env step {s_real}']
            if st == 'final':
                lines.append(f'final: {"SUCCESS" if ok else "FAIL"}')
            row.append(label(im.resize((400, 300)), lines))
        tiles.append(row)
    W, H = 400 * len(tiles[0]), 300 * len(tiles) + 30
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    ImageDraw.Draw(canvas).text((8, 6), title, fill=(0, 0, 0), font=FONT)
    for r, row in enumerate(tiles):
        for c, im in enumerate(row):
            canvas.paste(im, (400 * c, 30 + 300 * r))
    canvas.save(out)

def region(ax):
    ax.add_patch(Rectangle((REGION[0], REGION[1]), REGION[2] - REGION[0], REGION[3] - REGION[1],
                           fc=(0.2, 0.7, 0.3, 0.15), ec=(0.1, 0.5, 0.2), lw=1.5,
                           label='goal: BDDL stove_front_region (world xy)'))

def gt_paths(ax, run, state, color, name):
    t = trace(run, state); ok = outcome(run, state)
    low = t['ee'][:, 2] < 0.93   # rows with the EE near contact height (path drawn only there, for readability)
    ee = t['ee'].copy(); ee[~low] = np.nan
    ax.plot(ee[:, 0], ee[:, 1], color=color, lw=0.8, alpha=0.5, ls='--', label=f'{name}: EE path (z<0.93 m) [sim]')
    cc = t['cc']
    ax.plot(cc[:, 0], cc[:, 1], color=color, lw=2.2, label=f'{name}: cream cheese [sim, analysis-only]')
    ax.plot(*cc[0, :2], 'o', color='k', ms=6)
    ax.plot(*cc[-1, :2], 's', color=color, ms=8, mec='k')
    ax.annotate(f'{name} final ({"in" if ok else "out"})', cc[-1, :2], textcoords='offset points', xytext=(6, -12), fontsize=8, color=color)
    return t

def setup(ax, title):
    ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.set_xlabel('world x (m)  (+x = scene front, away from robot)'); ax.set_ylabel('world y (m)')
    ax.set_title(title, fontsize=10)

def topdown(pair_state, verbose_run, verbose_open_run, vstate, out):
    fig, axs = plt.subplots(1, 2, figsize=(15, 7))
    ax = axs[0]; region(ax)
    gt_paths(ax, 'round3/baseline_spark/task5', pair_state, 'tab:red', 'SPARK B0')
    gt_paths(ax, 'round3/ours/task5', pair_state, 'tab:blue', 'Ours')
    ax.plot([], [], 'o', color='k', label='cream cheese start [sim]')
    setup(ax, f'(a) Round-3 held-out state {pair_state}, Strict (no oracle)\nsimulator ground truth only (runs not verbose:\npolicy observations were not logged)')
    ax.legend(fontsize=7, loc='lower left')
    ax = axs[1]; region(ax)
    gt_paths(ax, verbose_open_run, vstate, 'tab:orange', 'open-loop exact')
    gt_paths(ax, verbose_run, vstate, 'tab:blue', 'Ours (servo)')
    off, _, _ = goal(verbose_run)
    tr = verbose_trials(verbose_run)[vstate - off]
    ax.plot(*tr['aim'], '*', color='k', ms=16, label='aim g (policy, from log tgt_post)')
    for a in tr['attempts']:
        obs = [c for c in a['checks'] if c['obs'] is not None]
        xs = [c['obs'][0] for c in obs]; ys = [c['obs'][1] for c in obs]
        ax.plot(xs, ys, 'x-', color='tab:purple', ms=9, mew=2, lw=1, label='policy observation p_k (log)' if a['a'] == 0 else None)
        for c in obs:
            ax.annotate(f"a{a['a']} s={c['traveled']:.2f} r={c['rem_obs']:+.3f}", c['obs'], textcoords='offset points', xytext=(6, 4), fontsize=7, color='tab:purple')
        ax.plot(a['behind'][0], a['behind'][1], '^', color='tab:gray', ms=7, label='commanded push start (behind spot, log)' if a['a'] == 0 else None)
    setup(ax, f'(b) Verbose run {verbose_run.split("/")[-1]} (friction x1), state {vstate}: policy observations (purple, from run.log)\nvs simulator ground truth; orange = {verbose_open_run.split("/")[-1]} (push_open_exact) on the same state')
    ax.legend(fontsize=7, loc='lower left')
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)

def webp(rows, state, out, width=360, every=4):
    seqs = []
    for name, run in rows:
        _, _, avail = frame(run, state, 0)
        seqs.append((name, run, avail, outcome(run, state)))
    n_end = max(s[2][-1] for s in seqs)
    frames = []
    for st in list(range(seqs[0][2][0], n_end + 1, every)) + [n_end] * 12:
        tiles = []
        for name, run, avail, ok in seqs:
            im, s_real, _ = frame(run, state, min(st, avail[-1]))
            lines = [f'{name}  step {s_real}']
            if st >= avail[-1]:
                lines.append('episode end: ' + ('SUCCESS' if ok else 'FAIL'))
            tiles.append(label(im.resize((width, 270)), lines))
        cv = Image.new('RGB', (width * len(tiles), 270))
        for i, t in enumerate(tiles):
            cv.paste(t, (width * i, 0))
        frames.append(cv)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0, quality=55, method=4)
    return os.path.getsize(out), len(frames)

if __name__ == '__main__':
    S = int(sys.argv[1]); VS = int(sys.argv[2]); FS = int(sys.argv[3])
    pair = [('SPARK open-loop (B0)', 'round3/baseline_spark/task5'), ('Ours (push_servo)', 'round3/ours/task5')]
    keyframes(pair, S, [14, 150, 250, 350], f'{OUT}/push_pair_keyframes.png',
              f'LIBERO-PRO Goal t5 "Push the cream cheese to the front of the stove" | round-3 held-out state {S} | Strict | same env steps per column (agentview)')
    topdown(S, 'round3/phys_push/servo_f1', 'round3/phys_push/open_f1', VS, f'{OUT}/push_topdown.png')
    print('webp', webp(pair, S, f'{OUT}/push_pair_state{S}.webp'))
    fr = [('open-loop exact, friction x0.3', 'round3/phys_push/open_f0.3'), ('Ours (servo), friction x0.3', 'round3/phys_push/servo_f0.3')]
    keyframes(fr, FS, [14, 60, 100, 130], f'{OUT}/push_friction03_keyframes.png',
              f'Friction x0.3 stress | t5 state {FS} | open = push_open_exact (one exact-length push), not B0 | agentview')
