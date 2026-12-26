"""Bounding volume hierarchy: a tree of boxes that finds ray and surface hits without testing every triangle."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..core.math3d import Array


class BVH(NamedTuple):
    """Binary tree over triangles. Inner nodes store the left child in ``first`` (the right one follows it);
    leaves store their first triangle in ``first`` and how many in ``size``. ``order`` sorts the triangles."""

    lo: Array
    hi: Array
    first: NDArray[np.int64]
    size: NDArray[np.int64]
    order: NDArray[np.int64]


def build(tri: Array, leaf: int = 4) -> BVH:
    """Build the tree for ``n x 3 x 3`` triangle corners, one level at a time.

    Every node is cut at the middle triangle along its longest side.
    """
    n = len(tri)
    t_lo, t_hi = tri.min(axis=1), tri.max(axis=1)
    mid = (t_lo + t_hi) / 2
    order = np.arange(n)
    rank = np.empty((n, 3), dtype=np.int64)  # place of each triangle along x, y and z
    for a in range(3):
        rank[np.argsort(mid[:, a], kind="stable"), a] = np.arange(n)
    start, size = np.array([0]), np.array([n])
    los, his, firsts, counts = [], [], [], []
    total = 1  # nodes numbered so far, including the level being built
    while len(start):
        # the nodes of a level cover separate ranges of ``order``
        idx = np.repeat(start - np.concatenate([[0], np.cumsum(size)[:-1]]), size) + np.arange(size.sum())
        owner = np.repeat(np.arange(len(start)), size)
        cut = np.concatenate([[0], np.cumsum(size)[:-1]])
        items = order[idx]
        los.append(np.minimum.reduceat(t_lo[items], cut))
        his.append(np.maximum.reduceat(t_hi[items], cut))
        span = np.maximum.reduceat(mid[items], cut) - np.minimum.reduceat(mid[items], cut)
        axis = np.argmax(span, axis=1)
        order[idx] = items[np.argsort(owner * n + rank[items, axis[owner]])]
        split = size > leaf
        k = np.cumsum(split) - 1
        firsts.append(np.where(split, total + 2 * k, start))
        counts.append(np.where(split, 0, size))
        half = size[split] // 2
        s = start[split]
        start = np.column_stack([s, s + half]).ravel()
        size = np.column_stack([half, size[split] - half]).ravel()
        total += len(start)
    return BVH(np.vstack(los), np.vstack(his), np.concatenate(firsts), np.concatenate(counts), order)


def ray_cast(tri: Array, origins: Array, directions: Array, tree: BVH | None = None) -> tuple[Array, NDArray[Any]]:
    """First hit of each ray: distance along ``directions`` (``inf`` for a miss) and triangle index (-1)."""
    tree = tree or build(tri)
    sorted_tri = tri[tree.order]
    m = len(origins)
    best, hit = np.full(m, np.inf), np.full(m, -1)
    with np.errstate(divide="ignore"):
        inv = 1 / np.where(directions == 0, 1e-300, directions)
    rays, nodes = np.arange(m), np.zeros(m, dtype=np.int64)
    while len(rays):
        a = (tree.lo[nodes] - origins[rays]) * inv[rays]
        b = (tree.hi[nodes] - origins[rays]) * inv[rays]
        near, far = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
        ok = (far >= np.maximum(near, 0)) & (near < best[rays])
        rays, nodes = rays[ok], nodes[ok]
        is_leaf = tree.size[nodes] > 0
        lr, ln = rays[is_leaf], nodes[is_leaf]
        if len(lr):
            c = tree.size[ln]
            r = np.repeat(lr, c)
            t = np.repeat(tree.first[ln] - np.concatenate([[0], np.cumsum(c)[:-1]]), c) + np.arange(c.sum())
            dist = _hit(sorted_tri[t], origins[r], directions[r])
            o = np.lexsort((dist, r))
            r, t, dist = r[o], t[o], dist[o]
            keep = np.concatenate([[True], r[1:] != r[:-1]]) & (dist < best[r])
            best[r[keep]], hit[r[keep]] = dist[keep], tree.order[t[keep]]
        rays, nodes = rays[~is_leaf], nodes[~is_leaf]
        rays, nodes = np.concatenate([rays, rays]), np.concatenate([tree.first[nodes], tree.first[nodes] + 1])
    return best, hit


def _hit(tri: Array, o: Array, d: Array) -> Array:
    """Moller-Trumbore distance for matching rows of triangles and rays."""
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    safe = np.where(np.abs(det) < 1e-300, 1, det)
    s = o - tri[:, 0]
    u = np.einsum("ij,ij->i", s, p) / safe
    q = np.cross(s, e1)
    v = np.einsum("ij,ij->i", d, q) / safe
    t = np.einsum("ij,ij->i", e2, q) / safe
    bad = (np.abs(det) < 1e-300) | (u < -1e-9) | (v < -1e-9) | (u + v > 1 + 1e-9) | (t <= 1e-9)
    return np.where(bad, np.inf, t)


def closest_on_triangles(p: Array, tri: Array) -> Array:
    """Nearest point on ``tri[i]`` to ``p[i]`` for every row."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b - a, c - a)
    nn = np.maximum(np.einsum("ij,ij->i", n, n), 1e-300)
    foot = p - n * (np.einsum("ij,ij->i", p - a, n) / nn)[:, None]
    inside = np.ones(len(p), dtype=bool)
    best, dist = foot.copy(), np.full(len(p), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        e = v - u
        inside &= np.einsum("ij,ij->i", np.cross(e, foot - u), n) >= 0
        s = np.clip(np.einsum("ij,ij->i", p - u, e) / np.maximum(np.einsum("ij,ij->i", e, e), 1e-300), 0, 1)
        q = u + e * s[:, None]
        d = np.einsum("ij,ij->i", p - q, p - q)
        closer = d < dist
        best[closer], dist[closer] = q[closer], d[closer]
    best[inside] = foot[inside]
    return best
