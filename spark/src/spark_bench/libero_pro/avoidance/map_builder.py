"""AvoidanceMapBuilder: a dense voxel cost map of free space from SPARK's own RGB-D frames (spec section 4.1).

Keypoints still define the goal; this map only says how expensive it is to pass through each voxel.

Pipeline per perception call (``fuse``, cached):
  depth of every camera -> world points (SPARK's OpenGL back-projection, ``sim_detect.backproject_mask``)
  -> workspace crop -> per-point label bits from the SAM3 masks (dilated)
Per node (``build``, cheap):
  drop table / robot / target / held points, keep the ``avoid`` set -> occupancy grid
  -> exact Euclidean distance transform d(v) -> cost A(v) and blocked mask

Pure numpy / scipy: no MuJoCo, no SAM3. The caller supplies the frames, the masks and the robot skeleton points.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, Union

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

from spark_bench.libero_pro.avoidance.config import AvoidanceConfig

__all__ = ['CameraFrame', 'AvoidanceMap', 'AvoidanceMapBuilder', 'backproject_depth', 'estimate_held_radius',
           'table_height']

AvoidSpec = Union[str, Sequence[str], None]


@dataclass
class CameraFrame:
    """One RGB-D view as SPARK holds it: metric depth (H, W), OpenGL camera pose, vertical FOV in degrees,
    and the SAM3 masks of this view (label -> bool (H, W))."""
    depth: np.ndarray
    cam_pos: np.ndarray
    cam_mat: np.ndarray
    fovy: float
    masks: dict = field(default_factory=dict)
    name: str = ''


def backproject_depth(depth: np.ndarray, cam_pos, cam_mat, fovy: float) -> tuple[np.ndarray, np.ndarray]:
    """World points of every pixel with depth in (0.01, 10) m and their flat pixel indices.

    Same convention as ``spark_core.sim_detect.backproject_mask`` (OpenGL camera: x right, y up, z backward).
    """
    h, w = depth.shape
    f = h / (2 * np.tan(np.deg2rad(fovy) / 2))
    flat = depth.reshape(-1)
    idx = np.flatnonzero((flat > 0.01) & (flat < 10) & np.isfinite(flat))
    ys, xs = np.divmod(idx, w)
    d = flat[idx]
    pts_cam = np.stack([(xs - w / 2) * d / f, -(ys - h / 2) * d / f, -d], axis=1)
    return pts_cam @ np.asarray(cam_mat, dtype=float).T + np.asarray(cam_pos, dtype=float), idx


def table_height(points: np.ndarray) -> float:
    """Table plane as in the VoxPoser port: the most populated 2 mm z bin, refined by the median within 5 mm."""
    z = points[:, 2]
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.002, 0.002))
    c = 0.5 * (edges[hist.argmax()] + edges[hist.argmax() + 1])
    return float(np.median(z[np.abs(z - c) < 0.005]))


def estimate_held_radius(points: np.ndarray, lo: float = 0.01, hi: float = 0.12) -> float:
    """Horizontal radius of a held object from its mask's world points at grasp time (half the 2-98 percentile
    footprint diagonal), clipped to [lo, hi]."""
    if points is None or len(points) < 10:
        return float('nan')
    ext = np.diff(np.percentile(points[:, :2], [2, 98], axis=0), axis=0)[0]
    return float(np.clip(0.5 * np.hypot(*ext), lo, hi))


class AvoidanceMap:
    """Voxel grid over the workspace: occupancy, metric clearance d(v), cost A(v) in [0, 1], blocked mask.

    Voxel (i, j, k) has its centre at ``origin + (i + 0.5, j + 0.5, k + 0.5) * voxel_size``.
    """

    def __init__(self, occupancy: np.ndarray, origin, voxel_size, *, r_hard: float, margin: float, sigma: float,
                 floor_z: Optional[float] = None, unknown: Optional[np.ndarray] = None, meta: Optional[dict] = None):
        self.occupancy = occupancy.astype(bool)
        self.origin = np.asarray(origin, dtype=float)
        self.voxel_size = np.broadcast_to(np.asarray(voxel_size, dtype=float), (3,)).copy()
        self.shape = self.occupancy.shape
        self.r_hard, self.margin, self.sigma = float(r_hard), float(margin), float(sigma)
        self.floor_z = floor_z
        self.unknown = unknown
        self.meta = dict(meta or {})
        obstacles = self.occupancy if unknown is None else (self.occupancy | unknown)
        if obstacles.any():
            self.dist = distance_transform_edt(~obstacles, sampling=self.voxel_size)
        else:
            self.dist = np.full(self.shape, np.inf)
        self.blocked = self.dist < self.r_hard
        band = (self.dist >= self.r_hard) & (self.dist < self.r_hard + self.margin)
        self.cost = np.zeros(self.shape)
        self.cost[band] = np.exp(-(self.dist[band] - self.r_hard) / self.sigma)
        self.floor = np.zeros(self.shape, dtype=bool)
        if floor_z is not None:
            zc = self.origin[2] + (np.arange(self.shape[2]) + 0.5) * self.voxel_size[2]
            self.floor[:, :, zc < floor_z] = True
            self.blocked |= self.floor

    # ---- coordinates -------------------------------------------------------------------------------------------
    @property
    def bounds_max(self) -> np.ndarray:
        return self.origin + np.asarray(self.shape) * self.voxel_size

    def world_to_voxel(self, xyz) -> np.ndarray:
        return np.floor((np.asarray(xyz, dtype=float) - self.origin) / self.voxel_size).astype(int)

    def voxel_to_world(self, ijk) -> np.ndarray:
        return self.origin + (np.asarray(ijk, dtype=float) + 0.5) * self.voxel_size

    def in_bounds(self, xyz) -> np.ndarray:
        v = self.world_to_voxel(xyz)
        return np.all((v >= 0) & (v < np.asarray(self.shape)), axis=-1)

    def clamp_voxel(self, ijk) -> np.ndarray:
        return np.clip(np.asarray(ijk, dtype=int), 0, np.asarray(self.shape) - 1)

    def _lookup(self, grid: np.ndarray, xyz, outside):
        xyz = np.asarray(xyz, dtype=float)
        v = self.world_to_voxel(xyz.reshape(-1, 3))
        ok = np.all((v >= 0) & (v < np.asarray(self.shape)), axis=1)
        out = np.full(len(v), outside, dtype=grid.dtype)
        out[ok] = grid[v[ok, 0], v[ok, 1], v[ok, 2]]
        return out.reshape(xyz.shape[:-1]) if xyz.ndim > 1 else out[0]

    # ---- queries -----------------------------------------------------------------------------------------------
    def A(self, xyz):
        """Soft cost in [0, 1] (1 at the edge of the blocked band); outside the grid counts as 0."""
        return self._lookup(self.cost, xyz, 0.0)

    def is_blocked(self, xyz):
        """Inside the hard radius of an obstacle, below the floor, or outside the grid."""
        return self._lookup(self.blocked, xyz, True)

    def clearance(self, xyz):
        """Metric distance from the voxel to the nearest occupied voxel (inf in an empty map)."""
        return self._lookup(self.dist, xyz, np.inf)

    def summary(self) -> dict:
        return {'shape': list(self.shape), 'voxel_size': self.voxel_size.round(5).tolist(),
                'occupied': int(self.occupancy.sum()), 'blocked': int(self.blocked.sum()),
                'unknown': int(self.unknown.sum()) if self.unknown is not None else None,
                'r_hard': self.r_hard, **self.meta}


class AvoidanceMapBuilder:
    """Fuses the frames of one perception call once, then builds a per-node AvoidanceMap cheaply."""

    def __init__(self, cfg: Optional[AvoidanceConfig] = None, *, bounds_min=None, bounds_max=None,
                 table_z: Optional[float] = None):
        self.cfg = cfg or AvoidanceConfig()
        self.bounds_min = None if bounds_min is None else np.asarray(bounds_min, dtype=float)
        self.bounds_max = None if bounds_max is None else np.asarray(bounds_max, dtype=float)
        self.table_z = table_z
        self.points = np.empty((0, 3))
        self.label_bits = np.empty(0, dtype=np.int64)
        self.core_bits = np.empty(0, dtype=np.int64)   # undilated masks of masked frames only (object geometry)
        self.labels: list[str] = []
        self.frames: list[CameraFrame] = []

    # ---- per perception call -----------------------------------------------------------------------------------
    def fuse(self, frames: Iterable[CameraFrame]) -> 'AvoidanceMapBuilder':
        """Back-project and concatenate all frames, crop to the workspace, tag points with their mask labels."""
        from spark_bench.libero_pro.avoidance.config import default_workspace

        self.frames = list(frames)
        self.labels = sorted({lbl for fr in self.frames for lbl in fr.masks})
        if len(self.labels) > 63:
            raise ValueError("at most 63 mask labels per perception call")
        bit = {lbl: np.int64(1) << i for i, lbl in enumerate(self.labels)}
        pts_all, bits_all, core_all, has_masks = [], [], [], []
        self._bit_images = []   # (frame, int64 label-bit image) of every frame with masks
        for fr in self.frames:
            pts, idx = backproject_depth(fr.depth, fr.cam_pos, fr.cam_mat, fr.fovy)
            img = np.zeros(fr.depth.shape, dtype=np.int64)
            core = np.zeros(fr.depth.shape, dtype=np.int64)
            for lbl, m in fr.masks.items():
                m = np.asarray(m, dtype=bool)
                if m.shape != fr.depth.shape:
                    raise ValueError(f"mask '{lbl}' shape {m.shape} != depth shape {fr.depth.shape}")
                core[m] |= bit[lbl]
                if self.cfg.mask_dilate_px > 0:
                    m = binary_dilation(m, iterations=self.cfg.mask_dilate_px)
                img[m] |= bit[lbl]
            bits = img.reshape(-1)[idx].copy()
            if fr.masks:
                self._bit_images.append((fr, img))
            pts_all.append(pts)
            bits_all.append(bits)
            core_all.append(core.reshape(-1)[idx])
            has_masks.append(np.full(len(pts), bool(fr.masks)))
        pts = np.concatenate(pts_all) if pts_all else np.empty((0, 3))
        bits = np.concatenate(bits_all) if bits_all else np.empty(0, dtype=np.int64)
        core = np.concatenate(core_all) if core_all else np.empty(0, dtype=np.int64)
        masked = np.concatenate(has_masks) if has_masks else np.empty(0, dtype=bool)
        if self.table_z is None:
            sel = pts
            if self.bounds_min is not None:
                sel = pts[np.all((pts[:, :2] > self.bounds_min[:2]) & (pts[:, :2] < self.bounds_max[:2]), axis=1)]
            if len(sel) == 0:
                raise ValueError("no depth points to fit the table plane")
            self.table_z = table_height(sel)
        if self.bounds_min is None or self.bounds_max is None:
            self.bounds_min, self.bounds_max = default_workspace(self.table_z)
        inside = np.all((pts >= self.bounds_min) & (pts < self.bounds_max), axis=1)
        self.points, self.label_bits, self.core_bits = pts[inside], bits[inside], core[inside]
        self._propagate_labels(masked[inside])
        return self

    def _propagate_labels(self, masked: np.ndarray) -> None:
        """Label the points of frames without masks: (1) by projection into every masked frame (inside a mask, at
        or up to label_projection_depth behind the surface seen there), (2) from the nearest labelled point within
        label_propagation_radius."""
        dst = ~masked
        if not dst.any():
            return
        depth_behind = self.cfg.label_projection_depth
        if depth_behind > 0:
            q = self.points[dst]
            add = np.zeros(len(q), dtype=np.int64)
            for fr, img in self._bit_images:
                h, w = fr.depth.shape
                f = h / (2 * np.tan(np.deg2rad(fr.fovy) / 2))
                pc = (q - np.asarray(fr.cam_pos, float)) @ np.asarray(fr.cam_mat, float)
                d = -pc[:, 2]
                ok = d > 0.01
                u = np.full(len(q), -1, dtype=int)
                v = np.full(len(q), -1, dtype=int)
                u[ok] = np.floor(pc[ok, 0] * f / d[ok] + w / 2).astype(int)
                v[ok] = np.floor(-pc[ok, 1] * f / d[ok] + h / 2).astype(int)
                ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
                seen = np.zeros(len(q))
                seen[ok] = fr.depth[v[ok], u[ok]]
                ok &= (seen > 0.01) & (d >= seen - 0.01) & (d <= seen + depth_behind)
                add[ok] |= img[v[ok], u[ok]]
            self.label_bits[np.flatnonzero(dst)] |= add
        r = self.cfg.label_propagation_radius
        src = masked & (self.label_bits != 0)
        dst = dst & (self.label_bits == 0)
        if r <= 0 or not src.any() or not dst.any():
            return
        d, j = cKDTree(self.points[src]).query(self.points[dst], distance_upper_bound=r)
        hit = np.isfinite(d)
        idx = np.flatnonzero(dst)[hit]
        self.label_bits[idx] |= self.label_bits[np.flatnonzero(src)[j[hit]]]

    # ---- per node ----------------------------------------------------------------------------------------------
    def has_label(self, label: Optional[str]) -> bool:
        """Whether any fused point carries ``label`` (False for a detection without a mask)."""
        return bool(label) and label in self.labels and bool(self._mask_of([label]).any())

    def label_points(self, label: str) -> np.ndarray:
        return self.points[self._mask_of([label])]

    def object_points(self, label: str) -> np.ndarray:
        """Points of ``label`` for its geometry (the held-object radius): undilated masks of the masked frames,
        above the table. label_points (dilated, plus wrist points labelled by projection) is for removal and
        also catches table points behind the object's silhouette. Falls back to label_points when empty."""
        sel = self._mask_of([label], self.core_bits)
        if self.table_z is not None:
            sel &= self.points[:, 2] > self.table_z + self.cfg.table_clearance + 0.005
        return self.points[sel] if sel.any() else self.label_points(label)

    def _mask_of(self, labels: Iterable[str], bits: Optional[np.ndarray] = None) -> np.ndarray:
        m = np.int64(0)
        for lbl in labels:
            if lbl in self.labels:
                m |= np.int64(1) << self.labels.index(lbl)
        return ((self.label_bits if bits is None else bits) & m) != 0

    def obstacle_points(self, *, target_labels: Sequence[str] = (), held_label: Optional[str] = None,
                        avoid: AvoidSpec = 'all', robot_points: Optional[np.ndarray] = None,
                        exclude_spheres: Sequence = (), return_mask: bool = False):
        """The fused points that are obstacles for this node (with return_mask, the boolean keep-mask over
        ``self.points`` instead)."""
        pts, keep = self.points, np.ones(len(self.points), dtype=bool)
        if avoid is None or avoid == 'none':
            keep[:] = False
            return keep if return_mask else pts[:0]
        keep &= pts[:, 2] > self.table_z + self.cfg.table_clearance          # support surface
        excluded = list(target_labels) + ([held_label] if held_label else [])
        if excluded:
            keep &= ~self._mask_of(excluded)                                   # goal object, held object
        for c, r in exclude_spheres:                                           # unmasked target / held object
            keep &= np.linalg.norm(pts - np.asarray(c, dtype=float), axis=1) >= r
        if avoid != 'all':                                                     # avoid: [labels]
            sel = self._mask_of(list(avoid))
            if self.cfg.avoid_unlabeled:
                sel |= self.label_bits == 0
            keep &= sel
        if robot_points is not None and len(robot_points) and keep.any():      # self-filter
            r = self.cfg.robot_filter_radius
            near = cKDTree(np.asarray(robot_points, dtype=float)).query(
                pts[keep], distance_upper_bound=r)[0] < r
            idx = np.flatnonzero(keep)
            keep[idx[near]] = False
        return keep if return_mask else pts[keep]

    def _grid(self) -> tuple[tuple[int, int, int], np.ndarray]:
        ext = self.bounds_max - self.bounds_min
        if self.cfg.voxel_size:
            shape = tuple(int(np.ceil(e / self.cfg.voxel_size)) for e in ext)
            vs = np.full(3, float(self.cfg.voxel_size))
        else:
            shape = tuple(int(n) for n in self.cfg.voxel_resolution)
            vs = ext / np.asarray(shape)
        return shape, vs

    def _unknown(self, shape, vs) -> np.ndarray:
        """Voxels that no frame observed: outside every image, or behind the observed surface."""
        ii, jj, kk = np.meshgrid(*(np.arange(n) for n in shape), indexing='ij')
        centres = self.bounds_min + (np.stack([ii, jj, kk], -1).reshape(-1, 3) + 0.5) * vs
        seen = np.zeros(len(centres), dtype=bool)
        for fr in self.frames:
            h, w = fr.depth.shape
            f = h / (2 * np.tan(np.deg2rad(fr.fovy) / 2))
            pc = (centres - np.asarray(fr.cam_pos)) @ np.asarray(fr.cam_mat)   # camera frame (row vectors)
            d = -pc[:, 2]
            front = d > 0.01
            u = np.full(len(d), -1.0)
            v = np.full(len(d), -1.0)
            u[front] = pc[front, 0] * f / d[front] + w / 2
            v[front] = -pc[front, 1] * f / d[front] + h / 2
            ok = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            obs = np.full(len(d), -np.inf)
            obs[ok] = fr.depth[v[ok].astype(int), u[ok].astype(int)]
            seen |= ok & (d <= obs + self.cfg.unknown_depth_tol)
        return ~seen.reshape(shape)

    def build(self, *, target_labels: Sequence[str] = (), held_label: Optional[str] = None,
              avoid: AvoidSpec = 'all', robot_points: Optional[np.ndarray] = None,
              holding: bool = False, held_radius: Optional[float] = None,
              margin: Optional[float] = None, exclude_spheres: Sequence = ()) -> AvoidanceMap:
        """AvoidanceMap for one node. ``holding`` (or a held_label) inflates r_hard by the held object's radius."""
        if self.bounds_min is None:
            raise RuntimeError("call fuse() first")
        cfg = self.cfg
        shape, vs = self._grid()
        obs = self.obstacle_points(target_labels=target_labels, held_label=held_label, avoid=avoid,
                                   robot_points=robot_points, exclude_spheres=exclude_spheres)
        occ = np.zeros(shape, dtype=bool)
        if len(obs):
            v = np.floor((obs - self.bounds_min) / vs).astype(int)
            v = v[np.all((v >= 0) & (v < np.asarray(shape)), axis=1)]
            if cfg.min_points_per_voxel <= 1:
                occ[v[:, 0], v[:, 1], v[:, 2]] = True
            else:
                flat = np.ravel_multi_index(v.T, shape)
                cnt = np.bincount(flat, minlength=int(np.prod(shape)))
                occ = (cnt >= cfg.min_points_per_voxel).reshape(shape)
        unknown = None
        if cfg.unknown_as_occupied and avoid not in (None, 'none'):
            unknown = self._unknown(shape, vs) & ~occ
        r_held = 0.0
        if holding or held_label:
            r_held = cfg.held_radius if held_radius is None or not np.isfinite(held_radius) else float(held_radius)
        r_hard = cfg.r_gripper + r_held
        return AvoidanceMap(occ, self.bounds_min, vs, r_hard=r_hard,
                            margin=cfg.margin if margin is None else float(margin), sigma=cfg.sigma,
                            floor_z=self.table_z + cfg.floor_clearance, unknown=unknown,
                            meta={'table_z': float(self.table_z), 'avoid': avoid if isinstance(avoid, str) or avoid is None
                                  else list(avoid), 'target_labels': list(target_labels), 'held_label': held_label,
                                  'n_obstacle_points': int(len(obs))})
