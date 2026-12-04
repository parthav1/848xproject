"""grounding_masks*.png from raw/probe_results.json + raw/S<state>_masks.npz + raw/S<state>_agentview.png (real SAM3 output)."""
import json, sys
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patches
from PIL import Image
D = '/fs/gamma-projects/FFD3D/Junhui/project_overview/v2/media_grounding'
res = json.load(open(f'{D}/raw/probe_results.json'))
COL = {'bottom drawer': (0.12, 0.47, 0.71), 'handle': (1.0, 0.5, 0.05)}
for s, rec in res.items():
    s = int(s)
    rgb = np.asarray(Image.open(f'{D}/raw/S{s}_agentview.png')).astype(float) / 255
    z = np.load(f'{D}/raw/S{s}_masks.npz')
    ch = {c['phrase']: c for c in rec['chosen']}
    dropped = [p for p in rec['kept_iou_rule'] if p not in rec['kept_centroid_rule'] and 'handle' in p]
    handle = dropped[0] if dropped else max((p for p in ch if 'handle' in p and ch[p]['centroid']), key=lambda p: ch[p]['score'], default=None)
    if handle is None or ch['bottom drawer']['centroid'] is None:
        print('state', s, 'no handle/bottom drawer mask; skip'); continue
    mA, mB = z['bottom_drawer'], z[handle.replace(' ', '_')]
    assert mA.shape == rgb.shape[:2], (mA.shape, rgb.shape)
    pr = rec['pairs'].get(f'bottom drawer | {handle}') or rec['pairs'][f'{handle} | bottom drawer']
    dist, iou = pr['centroid_dist_px'], pr['iou']
    cA, cB = ch['bottom drawer']['centroid'], ch[handle]['centroid']
    over = rgb.copy()
    for m, c in [(mA, COL['bottom drawer']), (mB, COL['handle'])]:
        over[m] = 0.45 * over[m] + 0.55 * np.array(c)
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    merged = dist < 30
    titles = [f'Original SPARK: centroid distance {dist:.1f} px {"<" if merged else ">="} 30 px\n'
              f'-> {"merged (handle phrase dropped)" if merged else "not merged"}; kept: {rec["kept_centroid_rule"]}',
              f'Ours: IoU {iou:.3f} {"<" if iou < 0.5 else ">="} 0.5 -> {"both kept" if iou < 0.5 else "merged"}\n'
              f'kept: {rec["kept_iou_rule"]}']
    for ax, t in zip(axs, titles):
        ax.imshow(over); ax.set_title(t, fontsize=15); ax.axis('off')
        for c, col in [(cA, COL['bottom drawer']), (cB, COL['handle'])]:
            ax.plot(*c, marker='+', ms=22, mew=3.5, color='white'); ax.plot(*c, marker='+', ms=18, mew=2, color=col)
    ys, xs = np.where(mA | mB); x0, x1, y0, y1 = xs.min() - 25, xs.max() + 25, ys.min() - 25, ys.max() + 25
    for ax in axs:   # zoom of the same pixels (no resampling of the masks beyond display)
        ia = ax.inset_axes([0.56, 0.52, 0.42, 0.46]); ia.imshow(over[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
        for c, col in [(cA, COL['bottom drawer']), (cB, COL['handle'])]:
            ia.plot(*c, marker='+', ms=26, mew=4, color='white'); ia.plot(*c, marker='+', ms=22, mew=2.5, color=col)
        ia.set_xticks([]); ia.set_yticks([]); ia.text(0.03, 0.02, 'zoom', transform=ia.transAxes, fontsize=13, bbox=dict(fc='white', alpha=0.8))
        for sp in ia.spines.values(): sp.set_edgecolor('black'); sp.set_linewidth(1.5)
        ax.add_patch(matplotlib.patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='black', lw=1.2))
        if ax is axs[0]:
            ia.plot([cA[0], cB[0]], [cA[1], cB[1]], color='red', lw=2.5)
    axs[0].plot([cA[0], cB[0]], [cA[1], cB[1]], color='red', lw=2)
    axs[0].text(max(cA[0], cB[0]) + 12, (cA[1] + cB[1]) / 2, f'{dist:.1f} px', color='red', fontsize=16, weight='bold',
                bbox=dict(fc='white', ec='red', alpha=0.85))
    axs[1].text(10, 470, f'IoU = |A∩B| / |A∪B| = {iou:.3f}\n|A| = {int(mA.sum())} px, |B| = {int(mB.sum())} px',
                fontsize=15, va='bottom', bbox=dict(fc='white', alpha=0.85))
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COL['bottom drawer'], label=f'A: SAM3 best mask for "bottom drawer" (score {ch["bottom drawer"]["score"]:.3f})'),
                        Patch(color=COL['handle'], label=f'B: SAM3 best mask for "{handle}" (score {ch[handle]["score"]:.3f})')],
               loc='lower center', ncol=2, fontsize=15, frameon=False)
    fig.suptitle(f'LIBERO-PRO goal task 0, state {s}: "open the bottom drawer of the cabinet" - planning-time agentview, real SAM3 output\n'
                 'Overlays (masks, + centroids, distance line) = actual SAM3 masks from the policy\'s _score_variants; '
                 'dedupe = policy\'s _dedupe_chosen', fontsize=14)
    plt.tight_layout(rect=(0, 0.06, 1, 0.93))
    name = 'grounding_masks.png' if s == 33 else f'grounding_masks_S{s}.png'
    fig.savefig(f'{D}/{name}', facecolor='white'); plt.close(fig)
    print(s, handle, dist, iou, name)
