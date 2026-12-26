"""Exact contact tests on solids: penetration depth, separation directions and drop distance."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core import math3d as m3
from ..core.math3d import Array
from ..core.node import Bounds, SceneNode

CONTACT_TOL = 1e-4  # overlaps up to 0.1 mm count as touching
_SLIVER = 1e-5  # mean thickness below which a boolean overlap is numerical noise
AXES = np.vstack([np.eye(3), -np.eye(3)])


@dataclass
class Part:
    """One mesh of an assembly, frozen in world space."""

    name: str
    solid: Any
    hull: Array
    convex: bool
    bounds: Bounds

    def moved(self, d: Array) -> Part:
        """Copy shifted by ``d``."""
        return Part(self.name, self.solid.translate(tuple(d)), self.hull + d, self.convex,
                    Bounds(self.bounds.min + d, self.bounds.max + d))


def parts_of(node: SceneNode) -> list[Part]:
    """World-space collision parts of a subtree."""
    out = []
    for mesh in node.meshes():
        hull = m3.transform_points(mesh.world_matrix, mesh.geometry.solid_hull_vertices)
        out.append(Part(mesh.name, mesh.world_solid, hull, mesh.geometry.convex,
                        Bounds(hull.min(axis=0), hull.max(axis=0))))
    return out


def _thick(solid: Any) -> bool:
    if solid.is_empty():
        return False
    return bool(solid.volume() > _SLIVER * solid.surface_area() / 2)


def parts_overlap(a: Part, b: Part) -> bool:
    """True when two parts share real volume (touching faces do not count)."""
    return a.bounds.overlaps(b.bounds, -1e-7) and _thick(a.solid ^ b.solid)


def _face_normals(points: Array) -> Array:
    from scipy.spatial import ConvexHull

    n = ConvexHull(points).equations[:, :3]
    return np.unique(np.round(n, 6), axis=0)


def _convex_depths(a: Part, b: Part) -> tuple[Array, Array]:
    """Directions and how far ``a`` must move along each to leave ``b`` (both convex)."""
    if len(a.hull) * len(b.hull) <= 60000:
        from scipy.spatial import ConvexHull

        eq = ConvexHull((b.hull[:, None] - a.hull[None]).reshape(-1, 3)).equations
        return eq[:, :3], -eq[:, 3]
    diff = b.bounds.center - a.bounds.center
    normals = np.vstack([_face_normals(b.hull), -_face_normals(a.hull), AXES, m3.normalize(diff, (0, 1, 0)),
                         -m3.normalize(diff, (0, 1, 0))])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return normals, (b.hull @ normals.T).max(axis=0) - (a.hull @ normals.T).min(axis=0)


def _clear_distance(a: Part, b: Part, d: Array, limit: float) -> float:
    """Distance ``a`` must move along ``d`` to leave ``b``; stops early past ``limit``."""
    if a.convex and b.convex:
        n, depth = _convex_depths(a, b)
        along = n @ d
        ok = along > 1e-9
        return max(0.0, float((depth[ok] / along[ok]).min()))
    s = 0.0
    for _ in range(64):
        shared = a.solid.translate(tuple(d * s)) ^ b.solid
        if not _thick(shared) or s > limit:
            break
        along = np.array(shared.to_mesh64().vert_properties[:, :3]) @ d
        s += max(1e-5, float(along.max() - along.min()))
    return s


def separation(a: Sequence[Part], b: Sequence[Part], directions: Array | None = None) -> tuple[float, Array] | None:
    """Smallest shift ``(distance, direction)`` that frees assembly ``a`` from ``b``.

    Returns ``None`` when they do not overlap. Exact for two convex solids. For concave shapes the result is
    the best over the world axes, the centre line and the face directions of the convex parts, so it always
    separates the objects but may be slightly longer than the true minimum.
    """
    hits = [(p, q) for p in a for q in b if parts_overlap(p, q)]
    if not hits:
        return None
    if len(a) == len(b) == 1 and a[0].convex and b[0].convex and directions is None:
        n, depth = _convex_depths(a[0], b[0])
        i = int(np.argmin(depth))
        return float(depth[i]), n[i]
    if directions is None:
        cand = [AXES]
        for p, q in hits:
            line = m3.normalize(p.bounds.center - q.bounds.center, (0, 1, 0))
            cand.append(line[None])
            if p.convex and q.convex:
                n, depth = _convex_depths(p, q)
                cand.append(n[np.argsort(depth)[:4]])
        directions = np.unique(np.round(np.vstack(cand), 9), axis=0)
    best, best_dir = np.inf, np.array([0.0, 1.0, 0.0])
    for d in directions:
        d = m3.normalize(d)
        s = 0.0
        for _ in range(32):
            moved = [p.moved(d * s) for p in a]
            still = [(p, q) for p in moved for q in b if parts_overlap(p, q)]
            if not still or s >= best:
                break
            s += max(1e-5, max(_clear_distance(p, q, d, best) for p, q in still))
        if s < best:
            best, best_dir = s, d
    return float(best), best_dir


def _column(part: Part, lo: Array, hi: Array, margin: float) -> Part:
    """Cut a detailed part down to the region under a footprint, so large terrain stays fast."""
    if part.solid.num_tri() < 1000:
        return part
    b = part.bounds
    low = np.array([lo[0] - margin, b.min[1] - 1, lo[2] - margin])
    high = np.array([hi[0] + margin, b.max[1] + 1, hi[2] + margin])
    if np.all(low[[0, 2]] <= b.min[[0, 2]]) and np.all(high[[0, 2]] >= b.max[[0, 2]]):
        return part
    cut = part.solid ^ type(part.solid).cube(tuple(high - low)).translate(tuple(low))
    return part if cut.is_empty() else Part(part.name, cut, part.hull, part.convex, b)


def drop_distance(obj: Sequence[Part], others: Sequence[Sequence[Part]]) -> tuple[float, int] | None:
    """How far ``obj`` can fall before it lands, and the index of the assembly it lands on.

    Advances by the true gap between the solids, so it never tunnels and handles any shape, including a
    plank that spans two supports. ``None`` means there is nothing underneath.
    """
    if not obj:
        return None
    lo = np.min([p.bounds.min for p in obj], axis=0)
    hi = np.max([p.bounds.max for p in obj], axis=0)
    flat = [(i, q) for i, group in enumerate(others) for q in group
            if q.bounds.min[1] < hi[1] and q.bounds.min[0] < hi[0] - 1e-6 and q.bounds.max[0] > lo[0] + 1e-6
            and q.bounds.min[2] < hi[2] - 1e-6 and q.bounds.max[2] > lo[2] + 1e-6]
    if not flat:
        return None
    floor = min(q.bounds.min[1] for _, q in flat)
    reach = max(0.05, float((hi - lo).max()))
    flat = [(i, _column(q, lo, hi, reach)) for i, q in flat]
    down = np.array([0.0, -1.0, 0.0])

    def blocker(s: float) -> int | None:
        moved = [p.moved(down * s) for p in obj]
        return next((i for i, q in flat for p in moved if parts_overlap(p, q)), None)

    hit = blocker(0.0)
    if hit is not None:
        return 0.0, hit
    s, creep = 0.0, 1e-3
    for _ in range(600):
        if hi[1] - s < floor:
            return None
        gap = np.inf
        for p in obj:
            at = p.solid.translate((0, -s, 0))
            for _, q in flat:
                if gap > 0:
                    gap = min(gap, at.min_gap(q.solid, min(gap, reach)))
        if gap > 1e-6:
            s += gap
            continue
        hit = blocker(s + 1e-4)
        if hit is not None:
            return s, hit
        while creep > 1e-4 and blocker(s + creep) is not None:  # sliding along a side face
            creep /= 2
        s += creep
        creep = min(creep * 2, 0.02)
    return None
