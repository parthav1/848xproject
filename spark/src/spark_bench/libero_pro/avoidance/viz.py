"""Debug output for the avoidance map (spec section 8): a 4-panel figure and a per-node .npz log.

Panels: 3D occupied voxels + obstacle points + path + start/goal; top-down (x-y) max cost with blocked
outline; front (x-z) and side (y-z) max cost. Use it to tune the table removal, the self-filter and target removal.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from spark_bench.libero_pro.avoidance.map_builder import AvoidanceMap

__all__ = ['plot_avoidance', 'save_node_log']


def _extent(amap: AvoidanceMap, a: int, b: int):
    lo, hi = amap.origin, amap.bounds_max
    return [lo[a], hi[a], lo[b], hi[b]]


def plot_avoidance(amap: AvoidanceMap, path: Optional[np.ndarray] = None, *, start=None, goal=None,
                   points: Optional[np.ndarray] = None, title: str = '', out: Optional[str] = None,
                   max_voxels: int = 6000, max_points: int = 8000):
    """Render the map (and optionally a path, the raw obstacle points, start and goal). Returns the figure."""
    import matplotlib
    if out is not None:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(14, 10))
    ax3 = fig.add_subplot(2, 2, 1, projection='3d')
    occ = np.argwhere(amap.occupancy)
    if len(occ) > max_voxels:
        occ = occ[rng.choice(len(occ), max_voxels, replace=False)]
    if len(occ):
        c = amap.voxel_to_world(occ)
        ax3.scatter(c[:, 0], c[:, 1], c[:, 2], s=2, c='0.45', alpha=0.5, label='occupied')
    if points is not None and len(points):
        p = points if len(points) <= max_points else points[rng.choice(len(points), max_points, replace=False)]
        ax3.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.5, c='tab:orange', alpha=0.3, label='obstacle points')

    def draw_path(ax, a, b):
        if path is not None and len(path):
            full = path if start is None else np.vstack([start, path])
            ax.plot(full[:, a], full[:, b], '-', c='tab:blue', lw=2)
            ax.plot(full[:, a], full[:, b], '.', c='tab:blue', ms=4)
        if start is not None:
            ax.plot(start[a], start[b], 'o', c='tab:green', ms=8)
        if goal is not None:
            ax.plot(goal[a], goal[b], '*', c='tab:red', ms=12)

    if path is not None and len(path):
        full = path if start is None else np.vstack([start, path])
        ax3.plot(full[:, 0], full[:, 1], full[:, 2], '-o', c='tab:blue', ms=2, lw=2, label='path')
    if start is not None:
        ax3.scatter(*start, c='tab:green', s=60, label='start')
    if goal is not None:
        ax3.scatter(*goal, c='tab:red', marker='*', s=150, label='goal')
    lo, hi = amap.origin, amap.bounds_max
    ax3.set_xlim(lo[0], hi[0]); ax3.set_ylim(lo[1], hi[1]); ax3.set_zlim(lo[2], hi[2])
    ax3.set_xlabel('x'); ax3.set_ylabel('y'); ax3.set_zlabel('z')
    ax3.legend(loc='upper left', fontsize=7)

    # Cost shown with blocked voxels at 1.5 so the hard band stands out above the soft band (max 1).
    show = np.where(amap.blocked & ~amap.floor, 1.5, amap.cost)
    for k, (axis, a, b, name) in enumerate([(2, 0, 1, 'top-down x-y'), (1, 0, 2, 'front x-z'),
                                             (0, 1, 2, 'side y-z')]):
        ax = fig.add_subplot(2, 2, k + 2)
        img = show.max(axis=axis)
        im = ax.imshow(img.T, origin='lower', extent=_extent(amap, a, b), aspect='auto', cmap='magma', vmin=0,
                       vmax=1.5)
        draw_path(ax, a, b)
        ax.set_title(f'{name}: max cost (1.5 = blocked)')
        ax.set_xlabel('xyz'[a]); ax.set_ylabel('xyz'[b])
    fig.colorbar(im, ax=fig.axes[1:], shrink=0.6)
    if title:
        fig.suptitle(title)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=110, bbox_inches='tight')
        plt.close(fig)
    return fig


def save_node_log(out: str, amap: AvoidanceMap, result=None, **extra) -> None:
    """Per-node record: occupancy, cost and blocked grids (compressed), path, and the plan summary as JSON."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    info = {'map': amap.summary(), **({'plan': result.log()} if result is not None else {}), **extra}
    np.savez_compressed(out, occupancy=amap.occupancy, cost=amap.cost.astype(np.float16), blocked=amap.blocked,
                        origin=amap.origin, voxel_size=amap.voxel_size,
                        waypoints=result.waypoints if result is not None else np.empty((0, 3)),
                        info=json.dumps(info, default=str))
