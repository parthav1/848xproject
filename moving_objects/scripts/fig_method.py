"""Method figure of the Temporal feedback slide: images -> physics rollouts (300 parameter draws) -> weighted futures -> ONE / MANY decision, every 0.35 s.
Real data: belt corner, scene 21, state 300, fast arm, at 7.7 s. The futures panel draws every third of the 300 futures (weights x3),
as saved by the FAN=1 run (run_fan.sh, export_fan.py); the 55 / 45 % split is computed on those 100.
Needs matplotlib, Pillow, ffmpeg and the Nimbus Roman font.   python fig_method.py"""
import os, subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Wedge
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ONE_C, MANY_C, NAVY, INK, LINE = '#175CC5', '#178F7C', '#0B2E6B', '#1a1a1a', '#3d4148'
CARD, EDGE = '#F7F8FA', '#C9CDD3'
plt.rcParams.update({'font.family': 'Nimbus Roman', 'mathtext.fontset': 'stix', 'font.size': 9})

d = np.load(f'{HERE}/../data/belt_corner_fan.npz')
K, tp, tm, X, w, end = int(d['K']), d['plate'], d['milk'], d['X'], d['w'], d['end']
n = len(X)
turn = end[:, 1] > .27                                     # futures that turn at the corner by the end of the 6.7 s rollout
share = float(w @ turn / w.sum())


def frame(k):
    """Frame k (0.05 s each) of the belt-corner video, MANY's quadrant without its label bar."""
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', f'{HERE}/../videos/21.mp4', '-vf', f'select=eq(n\\,{k})', '-vframes', '1',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    return Image.frombytes('RGB', (960, 720), raw).crop((480, 388, 960, 720))


frames = [frame(k) for k in (K - 14, K - 7, K)]           # 0.35 s apart

W, H = 9.1, 3.05
fig = plt.figure(figsize=(W, H), dpi=300)
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis('off')
def ax_at(x, y, w_, h_, z=2):
    a = fig.add_axes([x / W, y / H, w_ / W, h_ / H], zorder=z); a.set_xticks([]); a.set_yticks([])
    return a
def rbox(x, y, w_, h_, fc, ec='none', r=.09, lw=.8, z=0):
    bg.add_patch(FancyBboxPatch((x, y), w_, h_, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z))
def pill(xc, yc, s, fc='#F1F2F4', ec='#BFC4CA', size=10, color=INK, pw=.14, ph=.1, weight='normal', z=6):
    t = bg.text(xc, yc, s, ha='center', va='center', fontsize=size, color=color, fontweight=weight, zorder=z + 1)
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(bg.transData.inverted())
    rbox(bb.x0 - pw, bb.y0 - ph, bb.width + 2 * pw, bb.height + 2 * ph, fc, ec, r=min(.12, (bb.height + 2 * ph) / 2), lw=.8, z=z)
def path(xs, ys, head=True):
    bg.plot(xs, ys, color=LINE, lw=1.3, solid_joinstyle='round', solid_capstyle='round', zorder=3)
    if head:
        bg.add_patch(FancyArrowPatch((xs[-2], ys[-2]), (xs[-1], ys[-1]), arrowstyle='-|>,head_width=3,head_length=5', color=LINE, lw=1.3, shrinkA=0, shrinkB=0, zorder=3))

cy0, ch = 0.55, 1.85                                       # cards
C1, C2, C3, C4 = (0.05, 1.95), (2.17, 2.2), (4.59, 2.05), (6.86, 2.19)
for x, w_ in (C1, C2, C3, C4):
    rbox(x, cy0, w_, ch, CARD, EDGE, z=1)
for (xa, wa), (xb, _) in zip((C1, C2, C3), (C2, C3, C4)):
    path([xa + wa + .02, xb - .03], [cy0 + ch / 2] * 2)

# ---- card 1: three real images 0.35 s apart
for j, (im, lab) in enumerate(zip(frames, (r'$I_{t-2}$', r'$I_{t-1}$', r'$I_t$'))):
    x, y = 0.2 + .2 * j, 1.42 - .32 * j
    a = ax_at(x, y, 1.35, .88, z=2 + j); a.imshow(im, aspect='auto')
    for s in a.spines.values():
        s.set_color('white'); s.set_linewidth(1.6)
    t = fig.text((x + .08) / W, (y + .76) / H, lab, fontsize=9, va='center', zorder=10 + j,
                 bbox=dict(boxstyle='round,pad=.25,rounding_size=.5', fc='white', ec='#BFC4CA', lw=.7))

# ---- card 2: physics rollout
x0 = C2[0]
rbox(x0 + .12, cy0 + ch - .45, C2[1] - .24, .34, '#DCE8F6', z=2)
bg.text(x0 + C2[1] / 2, cy0 + ch - .28, 'Physics rollout', ha='center', va='center', fontsize=11, fontweight='bold', color=NAVY, zorder=3)
iy = 1.62                                                  # icon row centre
cx = [x0 + .40, x0 + 1.10, x0 + 1.80]
bg.plot([cx[0] - .2, cx[0] + .12, cx[0] + .12], [iy - .1, iy - .1, iy + .2], color='#777', lw=1, ls=(0, (2, 1.5)), zorder=3)   # object ahead
bg.add_patch(Circle((cx[0] + .12, iy + .2), .055, fc='#9a9a9a', ec='none', zorder=4))
bg.add_patch(Circle((cx[0] - .2, iy - .1), .06, fc=INK, ec='none', zorder=4))
bg.add_patch(Circle((cx[1] - .17, iy + .05), .06, fc=INK, ec='none', zorder=4))                                               # contact
bg.add_patch(FancyArrowPatch((cx[1] - .09, iy + .05), (cx[1] + .1, iy + .05), arrowstyle='-|>,head_width=2.4,head_length=3.5', color=INK, lw=1.1, zorder=4))
bg.plot([cx[1] + .17, cx[1] + .17], [iy - .2, iy + .3], color=INK, lw=2, zorder=4)
bg.add_patch(Circle((cx[2], iy + .25), .06, fc=INK, ec='none', zorder=4))                                                      # gravity
bg.add_patch(FancyArrowPatch((cx[2], iy + .17), (cx[2], iy - .1), arrowstyle='-|>,head_width=2.4,head_length=3.5', color=INK, lw=1.1, zorder=4))
bg.plot([cx[2] - .2, cx[2] + .2], [iy - .17, iy - .17], color=INK, lw=1.6, zorder=4)
for x, s in zip(cx, ('object\nahead', 'contact', 'gravity')):
    bg.text(x - (.04 if s.startswith('obj') else 0), iy - .3, s, ha='center', va='top', fontsize=8, linespacing=1.0, zorder=4)
for x in (x0 + .75, x0 + 1.45):
    bg.plot([x, x], [iy - .45, iy + .32], color='#C9CDD3', lw=.8, zorder=3)
rbox(x0 + .12, cy0 + .1, C2[1] - .24, .34, '#E6EEF8', z=2)
bg.text(x0 + C2[1] / 2, cy0 + .27, r'$\theta_i \sim p(\theta),\quad i = 1 \ldots 300$', ha='center', va='center', fontsize=10, zorder=3)

# ---- card 3: weighted futures (top-down view of the real run)
x0 = C3[0]
a = ax_at(x0 + .1, cy0 + .42, C3[1] - .2, ch - .52, z=3)
a.patch.set_alpha(0)
for s in a.spines.values():
    s.set_visible(False)
a.plot(tm[:, 0], tm[:, 1], color='#a8a8a8', lw=1.6, ls=(0, (3, 2)), zorder=1)
a.plot(tp[:K + 1, 0], tp[:K + 1, 1], color=INK, lw=2, zorder=3)
for i in np.argsort(w):
    a.plot(X[:n, i, 0], X[:n, i, 1], color=MANY_C, lw=1.2, alpha=float(np.clip(w[i] * 40, .08, .85)), zorder=4)
a.scatter(*tp[K], s=22, color=INK, zorder=6)
a.set_xlim(-.088, -.008); a.set_ylim(.226, .284)
a.text(tp[K, 0], tp[K, 1] - .004, r'$x_t$', ha='center', va='top', fontsize=10)
a.text(tm[-1, 0] - .0015, .282, 'milk', ha='right', va='top', fontsize=8.5, color='#888')
a.text(-.0315, .262, f'{share:.0%}', ha='right', fontsize=10, color=MANY_C, fontweight='bold')
a.text(-.012, .2325, f'{1 - share:.0%}', ha='right', fontsize=10, color=MANY_C, fontweight='bold')
bg.text(x0 + C3[1] / 2, cy0 + .22, r'futures $x_i$, weights $w_i$', ha='center', va='center', fontsize=10)

# ---- card 4: decision
x0 = C4[0]
rbox(x0 + .1, cy0 + 1.08, C4[1] - .2, .67, '#EEF2F8', z=2)
pill(x0 + .42, cy0 + 1.53, 'ONE', fc='#DCE8F6', ec='none', size=11, color=ONE_C, weight='bold', pw=.1, ph=.06)
bg.text(x0 + .85, cy0 + 1.53, r'one future, $\theta = \bar\theta$', fontsize=9.5, va='center', zorder=4)
bg.text(x0 + .85, cy0 + 1.25, r'$\rightarrow$ act now', fontsize=9.5, va='center', color=ONE_C, style='italic', zorder=4)
bg.plot([x0 + .12, x0 + C4[1] - .12], [cy0 + .99] * 2, color='#D5D9DE', lw=.7, zorder=2)
pill(x0 + .47, cy0 + .76, 'MANY', fc='#DDF0EC', ec='none', size=11, color=MANY_C, weight='bold', pw=.1, ph=.06)
bg.text(x0 + .17, cy0 + .43, r'$a = \max_k \sum_{i \in k} w_i$', fontsize=9.5, va='center', zorder=4)
bg.text(x0 + .17, cy0 + .15, r'act if $a \geq 0.8$, else wait', fontsize=9.5, va='center', zorder=4)
dx, dy, r = x0 + 1.78, cy0 + .58, .3                      # agreement in this run: 0.55 < 0.8
bg.add_patch(Wedge((dx, dy), r, 90 - 360 * share, 90, width=.08, fc=MANY_C, ec='none', zorder=4))
bg.add_patch(Wedge((dx, dy), r, 90, 450 - 360 * share, width=.08, fc='#E1E4E8', ec='none', zorder=4))
th = np.deg2rad(90 - 360 * .8)
bg.plot([dx + (r - .09) * np.cos(th), dx + (r + .05) * np.cos(th)], [dy + (r - .09) * np.sin(th), dy + (r + .05) * np.sin(th)], color=INK, lw=1, zorder=5)
bg.text(dx + (r + .16) * np.cos(th), dy + (r + .13) * np.sin(th), '0.8', ha='center', va='center', fontsize=7.5, zorder=5)
bg.text(dx, dy, f'{share:.2f}', ha='center', va='center', fontsize=11, fontweight='bold', zorder=5)
bg.text(dx, dy - r - .05, 'wait', ha='center', va='top', fontsize=10.5, color=MANY_C, fontweight='bold', zorder=5)

# ---- loops: weight update from the newest image, next time step
xm = C3[0] + C3[1] * .55
path([0.62, 0.62, xm, xm], [cy0 + ch, 2.78, 2.78, cy0 + ch + .03])
pill(2.85, 2.78, r'$w_i \leftarrow w_i \cdot p(I_t \mid x_i)$', size=11)
xd = C4[0] + C4[1] * .7
path([xd, xd, 0.32, 0.32], [cy0, 0.2, 0.2, cy0 - .03])
pill(4.5, 0.2, r'$t \leftarrow t + 0.35\ \mathrm{s}$', size=11)
fig.savefig(f'{HERE}/../slides/method.png', facecolor='white', bbox_inches='tight', pad_inches=.03)
print('turn share', round(share, 3))
