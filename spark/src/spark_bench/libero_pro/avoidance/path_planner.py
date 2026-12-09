"""PathPlanner: a path from the end-effector to a keypoint goal through an AvoidanceMap (spec section 4.2).

Default: A* on the voxel grid, 26-connected; edge cost = step_length * (1 + w_avoid * A(v_next)); blocked voxels are
not traversable; heuristic = Euclidean distance (admissible: every edge costs at least its length). The goal
attraction is implicit (path ends at g, length is minimised): the analytic equivalent of VoxPoser's affordance map
for a single keypoint.

Optional: VoxPoser-style greedy descent on C(v) = w_aff * |v - g| + w_avoid * A(v) (can stall in a local minimum).

Goal handling: plan to g_pre = g + approach_dist * approach_dir, then a straight g_pre -> g segment with avoidance off.
A blocked g_pre moves to the nearest free voxel within goal_tolerance. A blocked start may cross the inflated band
(never an occupied voxel unless the start itself is one) within escape_dist of the start, at escape_penalty x cost.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import label as cc_label

from spark_bench.libero_pro.avoidance.config import AvoidanceConfig
from spark_bench.libero_pro.avoidance.map_builder import AvoidanceMap

__all__ = ['PathPlanner', 'PlanResult']

# Failure reasons passed to recovery (spec section 6) plus two bounds checks.
GOAL_BLOCKED = 'no_path: goal_blocked'
START_BLOCKED = 'no_path: start_blocked'
DISCONNECTED = 'no_path: disconnected'
LOCAL_MINIMUM = 'no_path: local_minimum'          # greedy only
GOAL_OUTSIDE = 'no_path: goal_outside_workspace'


@dataclass
class PlanResult:
    path_found: bool
    waypoints: np.ndarray                         # (N, 3) world points after the start, ending at g when found
    reason: Optional[str] = None
    goal: Optional[np.ndarray] = None
    pre_goal: Optional[np.ndarray] = None         # g_pre actually used (after a blocked-goal shift)
    approach_index: Optional[int] = None          # waypoints[approach_index] is g_pre; from there on the straight approach
    escape_used: bool = False
    min_clearance: float = float('inf')           # over the planned part (start -> g_pre)
    max_cost: float = 0.0
    length: float = 0.0
    plan_time_s: float = 0.0
    n_expanded: int = 0
    raw_voxel_path: Optional[np.ndarray] = field(default=None, repr=False)

    def log(self) -> dict:
        return {'path_found': self.path_found, 'reason': self.reason, 'n_waypoints': int(len(self.waypoints)),
                'min_clearance': None if not np.isfinite(self.min_clearance) else round(float(self.min_clearance), 4),
                'max_cost': round(float(self.max_cost), 4), 'length': round(float(self.length), 4),
                'plan_time_s': round(self.plan_time_s, 4), 'n_expanded': self.n_expanded,
                'escape_used': self.escape_used}


_OFFSETS = np.array([o for o in itertools.product((-1, 0, 1), repeat=3) if o != (0, 0, 0)], dtype=int)


class PathPlanner:
    def __init__(self, cfg: Optional[AvoidanceConfig] = None):
        self.cfg = cfg or AvoidanceConfig()

    # ---- public ------------------------------------------------------------------------------------------------
    def plan(self, start, goal, amap: AvoidanceMap, *, approach_dir=(0.0, 0.0, 1.0),
             approach_dist: Optional[float] = None) -> PlanResult:
        t0 = time.perf_counter()
        cfg = self.cfg
        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)
        a_dir = np.asarray(approach_dir, dtype=float)
        a_dir = a_dir / (np.linalg.norm(a_dir) or 1.0)
        a_dist = cfg.approach_dist if approach_dist is None else float(approach_dist)
        g_pre = goal + a_dist * a_dir

        def fail(reason, **kw):
            return PlanResult(False, np.empty((0, 3)), reason=reason, goal=goal, pre_goal=g_pre,
                              plan_time_s=time.perf_counter() - t0, **kw)

        if not amap.in_bounds(g_pre):
            return fail(GOAL_OUTSIDE)
        s_vox = amap.clamp_voxel(amap.world_to_voxel(start))   # a start above the box plans from its edge
        g_vox = amap.world_to_voxel(g_pre)
        if amap.blocked[tuple(g_vox)]:
            g_vox = self._nearest_free(amap, g_pre, cfg.goal_tolerance)
            if g_vox is None:
                return fail(GOAL_BLOCKED)
            g_pre = amap.voxel_to_world(g_vox)

        escape = None
        if amap.blocked[tuple(s_vox)]:
            escape = self._escape_region(amap, s_vox, cfg.escape_dist)

        if cfg.planner == 'greedy':
            vpath, n_exp, reason = self._greedy(amap, s_vox, g_vox, g_pre, escape)
        else:
            vpath, n_exp, reason = self._astar(amap, s_vox, g_vox, escape)
        if vpath is None:
            if reason is None:
                reason = START_BLOCKED if escape is not None else DISCONNECTED
            return fail(reason, n_expanded=n_exp, escape_used=escape is not None)

        pts = amap.voxel_to_world(vpath)
        pts[-1] = g_pre                                     # exact pre-goal, not the voxel centre
        # Leading voxels inside the escape region are kept as planned (a straight shortcut from a blocked voxel
        # would be rejected anyway); the rest, from the first free voxel on, is shortcut-smoothed.
        n_escape = 0
        if escape is not None:
            in_esc = escape[tuple(vpath.T)] & amap.blocked[tuple(vpath.T)]
            n_escape = int(np.argmin(in_esc)) if not in_esc.all() else len(vpath)
        pts = np.vstack([start, pts])
        free = self._shortcut(amap, pts[n_escape + 1:] if n_escape else pts)
        smooth = np.vstack([pts[:n_escape + 1], free]) if n_escape else free
        planned = self._resample(smooth, cfg.waypoint_spacing)
        approach = self._resample(np.vstack([g_pre, goal]), cfg.waypoint_spacing)[1:]
        waypoints = np.vstack([planned[1:], approach])
        dense = self._resample(free, float(amap.voxel_size.min()) / 2) if len(free) else np.empty((0, 3))
        clear = amap.clearance(dense) if len(dense) else np.array([np.inf])
        cost = amap.A(dense) if len(dense) else np.array([0.0])
        return PlanResult(True, waypoints, goal=goal, pre_goal=g_pre, approach_index=max(len(planned) - 2, 0),
                          escape_used=escape is not None, min_clearance=float(np.min(clear)),
                          max_cost=float(np.max(cost)), length=self._arc(np.vstack([start, waypoints])),
                          plan_time_s=time.perf_counter() - t0, n_expanded=n_exp, raw_voxel_path=vpath)

    # ---- goal / start handling -----------------------------------------------------------------------------------
    @staticmethod
    def _nearest_free(amap: AvoidanceMap, p, radius: float) -> Optional[np.ndarray]:
        c = amap.world_to_voxel(p)
        r = np.ceil(radius / amap.voxel_size).astype(int)
        lo = np.maximum(c - r, 0)
        hi = np.minimum(c + r + 1, np.asarray(amap.shape))
        sub = amap.blocked[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        free = np.argwhere(~sub) + lo
        if len(free) == 0:
            return None
        d = np.linalg.norm(amap.voxel_to_world(free) - p, axis=1)
        ok = d <= radius
        if not ok.any():
            return None
        return free[ok][np.argmin(d[ok])]

    @staticmethod
    def _escape_region(amap: AvoidanceMap, s_vox, radius: float) -> np.ndarray:
        """Blocked voxels within ``radius`` of the start that are connected to it; occupied voxels and the floor are
        excluded unless the start itself lies in them."""
        cand = amap.blocked.copy()
        if not amap.occupancy[tuple(s_vox)]:
            cand &= ~amap.occupancy
        if not amap.floor[tuple(s_vox)]:
            cand &= ~amap.floor
        r = np.ceil(radius / amap.voxel_size).astype(int)
        lo = np.maximum(s_vox - r, 0)
        hi = np.minimum(s_vox + r + 1, np.asarray(amap.shape))
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        sub = cand[sl]
        ii, jj, kk = np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi)), indexing='ij')
        d = np.linalg.norm((np.stack([ii, jj, kk], -1) - s_vox) * amap.voxel_size, axis=-1)
        sub = sub & (d <= radius)
        out = np.zeros(amap.shape, dtype=bool)
        if not sub[tuple(s_vox - lo)]:
            out[tuple(s_vox)] = True
            return out
        lab, _ = cc_label(sub, structure=np.ones((3, 3, 3)))
        out[sl] = lab == lab[tuple(s_vox - lo)]
        return out

    # ---- search ----------------------------------------------------------------------------------------------------
    def _astar(self, amap: AvoidanceMap, s_vox, g_vox, escape):
        nx, ny, nz = amap.shape
        sx, sy, sz = (float(v) for v in amap.voxel_size)
        # Hot loop on plain Python lists / bytearrays: NumPy scalar indexing is several times slower per access.
        blocked = amap.blocked.ravel().tolist()
        cost = amap.cost.ravel().tolist()
        esc = escape.ravel().tolist() if escape is not None else None
        w = float(self.cfg.w_avoid)
        pen = float(self.cfg.escape_penalty)
        strides = (ny * nz, nz, 1)
        offs = [(int(o[0]), int(o[1]), int(o[2]),
                 int(o[0] * strides[0] + o[1] * strides[1] + o[2]),
                 math.sqrt((o[0] * sx) ** 2 + (o[1] * sy) ** 2 + (o[2] * sz) ** 2)) for o in _OFFSETS]
        gx, gy, gz = (int(v) for v in g_vox)
        start = int(np.ravel_multi_index(tuple(s_vox), amap.shape))
        goal = int(np.ravel_multi_index(tuple(g_vox), amap.shape))
        sqrt = math.sqrt
        inf = math.inf
        n_tot = nx * ny * nz
        g_score = [inf] * n_tot
        parent = {start: -1}
        closed = bytearray(n_tot)
        g_score[start] = 0.0
        si, sj, sk = (int(v) for v in s_vox)
        heap = [(sqrt(((si - gx) * sx) ** 2 + ((sj - gy) * sy) ** 2 + ((sk - gz) * sz) ** 2), 0.0, start, si, sj, sk)]
        push, pop = heapq.heappush, heapq.heappop
        n_exp = 0
        max_exp = self.cfg.max_expansions
        while heap:
            f, g, n, i, j, k = pop(heap)
            if closed[n]:
                continue
            if n == goal:
                path = []
                while n != -1:
                    path.append(n)
                    n = parent[n]
                return np.array(np.unravel_index(path[::-1], amap.shape)).T, n_exp, None
            closed[n] = 1
            n_exp += 1
            if n_exp > max_exp:
                break
            interior = 0 < i < nx - 1 and 0 < j < ny - 1 and 0 < k < nz - 1
            for di, dj, dk, dn, step in offs:
                a = i + di
                b = j + dj
                c = k + dk
                if not interior and (a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz):
                    continue
                m = n + dn
                if closed[m]:
                    continue
                if blocked[m]:
                    if esc is None or not esc[m]:
                        continue
                    ng = g + step * pen * (1.0 + w)
                else:
                    ng = g + step * (1.0 + w * cost[m])
                if ng < g_score[m]:
                    g_score[m] = ng
                    parent[m] = n
                    push(heap, (ng + sqrt(((a - gx) * sx) ** 2 + ((b - gy) * sy) ** 2 + ((c - gz) * sz) ** 2),
                                ng, m, a, b, c))
        return None, n_exp, None

    def _greedy(self, amap: AvoidanceMap, s_vox, g_vox, g_pre, escape):
        """VoxPoser-style descent: step to the 26-neighbour with the lowest w_aff*|v-g| + w_avoid*A(v)."""
        cfg = self.cfg
        cur = np.asarray(s_vox, dtype=int)
        path = [cur.copy()]
        visited = {tuple(cur)}
        shape = np.asarray(amap.shape)
        g_ctr = amap.voxel_to_world(g_vox)   # the goal voxel's centre: a unique minimum (g_pre may tie two voxels)

        def C(v):
            return cfg.w_aff * np.linalg.norm(amap.voxel_to_world(v) - g_ctr) + cfg.w_avoid * amap.cost[tuple(v)]

        for n in range(cfg.greedy_max_steps):
            if np.array_equal(cur, g_vox):
                return np.array(path), n, None
            best, best_c = None, C(cur)
            for o in _OFFSETS:
                v = cur + o
                if np.any(v < 0) or np.any(v >= shape) or tuple(v) in visited:
                    continue
                if amap.blocked[tuple(v)] and not (escape is not None and escape[tuple(v)]):
                    continue
                c = C(v)
                if c < best_c:
                    best, best_c = v, c
            if best is None:
                return None, n, LOCAL_MINIMUM
            cur = best
            visited.add(tuple(cur))
            path.append(cur.copy())
        return None, cfg.greedy_max_steps, LOCAL_MINIMUM

    # ---- post-processing -------------------------------------------------------------------------------------------
    @staticmethod
    def _arc(pts: np.ndarray) -> float:
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0

    @staticmethod
    def _traversed(amap: AvoidanceMap, a, b) -> np.ndarray:
        """One point inside every voxel the segment a-b passes through (exact: the midpoints between consecutive
        crossings of voxel boundary planes), plus both end points."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        d = b - a
        ts = [np.array([0.0, 1.0])]
        for ax in range(3):
            if abs(d[ax]) < 1e-12:
                continue
            ga = (a[ax] - amap.origin[ax]) / amap.voxel_size[ax]
            gb = (b[ax] - amap.origin[ax]) / amap.voxel_size[ax]
            planes = np.arange(np.ceil(min(ga, gb)), np.floor(max(ga, gb)) + 1)
            ts.append((planes - ga) / (gb - ga))
        t = np.unique(np.clip(np.concatenate(ts), 0, 1))
        mids = np.concatenate([[0.0], 0.5 * (t[:-1] + t[1:]), [1.0]])
        return a + mids[:, None] * d

    @classmethod
    def _segment_ok(cls, amap: AvoidanceMap, a, b, max_cost: float) -> bool:
        s = cls._traversed(amap, a, b)
        return not np.any(amap.is_blocked(s)) and float(np.max(amap.A(s))) <= max_cost + 1e-9

    def _shortcut(self, amap: AvoidanceMap, pts: np.ndarray) -> np.ndarray:
        """Greedy shortcut: from each kept point jump to the farthest later point whose straight segment is free and
        never costlier than the stretch of path it replaces (keeps the clearance preference). The first point may be
        the exact start just outside its voxel; it is kept as is."""
        if len(pts) <= 2:
            return pts
        vertex_cost = amap.A(pts)
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1:
                if self._segment_ok(amap, pts[i], pts[j], float(vertex_cost[i:j + 1].max())):
                    break
                j -= 1
            out.append(pts[j])
            i = j
        return np.array(out)

    @staticmethod
    def _resample(pts: np.ndarray, spacing: float) -> np.ndarray:
        """Insert points so no segment is longer than ``spacing``; every corner is kept."""
        out = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
            out.extend(a + (b - a) * t for t in np.arange(1, n + 1) / n)
        return np.array(out)
