"""Shape-changing motions: morphing one mesh into another and drawing meshes on."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.errors import InvalidParameterError
from ..core.math3d import Array
from ..geometry import meshops as ops
from ..geometry.bvh import build, closest_on_triangles, ray_cast
from ..geometry.mesh import Geometry, Mesh
from ..geometry.tools import _along
from .easing import EaseFn

if TYPE_CHECKING:
    from .actions import Sampler


def _landing(points: Array, center: Array, v: Array, f: Any) -> Array:
    """Where each point of one shape ends up on another: the outer surface in the same direction from the
    middle, or the nearest point where that direction misses."""
    goal = (v.min(axis=0) + v.max(axis=0)) / 2
    d = points - center
    length = np.linalg.norm(d, axis=1, keepdims=True)
    d = np.where(length > 1e-9, d / np.maximum(length, 1e-9), (0.0, 1.0, 0.0))
    far = float(np.ptp(v, axis=0).max()) * 2
    tri = v[f]
    t, hit = ray_cast(tri, goal + d * far, -d, build(tri))
    out = goal + d * (far - np.where(hit < 0, 0, t))[:, None]
    from scipy.spatial import cKDTree

    miss = np.flatnonzero(hit < 0)
    if len(miss):
        q = points[miss] - center + goal
        near = cKDTree(tri.mean(axis=1)).query(q, k=min(8, len(tri)))[1].reshape(len(q), -1)
        options = np.stack([closest_on_triangles(q, tri[near[:, k]]) for k in range(near.shape[1])])
        pick = np.linalg.norm(options - q, axis=2).argmin(axis=0)
        out[miss] = options[pick, np.arange(len(q))]
    return out


def morph(mesh: Mesh, target: Mesh, duration: float, ease: EaseFn) -> dict[str, Sampler]:
    """Channels that carry ``mesh`` into the shape and colour of ``target``."""
    if not isinstance(target, Mesh):
        raise InvalidParameterError("morph_to needs a mesh.", suggestion="Pass e.g. s3d.Sphere(0.5).")
    a, b = mesh.geometry, target.geometry
    m0, m1 = mesh.material, target.material
    lines: tuple[Any, Any] = getattr(mesh, "points", None), getattr(target, "points", None)
    if a.positions.shape == b.positions.shape and np.array_equal(a.faces, b.faces):
        start, end = a, b.positions
    elif lines[0] is not None and lines[1] is not None:
        n = max(len(lines[0]), len(lines[1]))
        p, q = (_resample(x, n) for x in lines)
        radius = getattr(mesh, "radius", 0.01), getattr(target, "radius", 0.01)
        va, f, _, _ = ops.tubes([p], radius[0])
        vb = ops.tubes([q], radius[1])[0]
        start = Geometry.from_arrays(va, f, crease=80)
        end = vb[start.source]
    else:
        v, f = a.welded
        v, f = ops.refine(v, f, 0.04 * float(np.ptp(v, axis=0).max()))
        start = Geometry.from_arrays(v, f, crease=60)
        end = _landing(v, (v.min(axis=0) + v.max(axis=0)) / 2, *b.welded)[start.source]
    c0, c1 = np.array(m0.base_color), np.array(m1.base_color)

    def shape(tau: float) -> Geometry:
        u = ease(tau / duration)
        if tau >= duration:
            return b
        return a if u <= 0 else start.deformed(start.positions + (end - start.positions) * u)

    def look(tau: float) -> object:
        u = float(np.clip(ease(tau / duration), 0, 1))
        if tau >= duration:
            return m1
        return m0 if u <= 0 or m0.texture else m0.with_(base_color=tuple(c0 + (c1 - c0) * u), roughness=m0.roughness + (m1.roughness - m0.roughness) * u,
                                                        metallic=m0.metallic + (m1.metallic - m0.metallic) * u)
    return {"geometry": shape, "material": look}


def _resample(p: Array, n: int) -> Array:
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return np.column_stack([np.interp(np.linspace(0, s[-1], n), s, p[:, k]) for k in range(3)])


def reveal(mesh: Mesh, axis: str, duration: float, ease: EaseFn) -> dict[str, Sampler]:
    """Channel that uncovers the mesh."""
    g = mesh.geometry
    line = getattr(mesh, "points", None)
    if line is not None:
        radius = getattr(mesh, "radius", 0.01)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])

        def grow(tau: float) -> Geometry:
            if tau >= duration:
                return g
            end = max(1e-4, float(np.clip(ease(tau / duration), 0, 1))) * s[-1]
            cut = np.minimum(s, end)  # points past the tip gather at the tip
            p = np.column_stack([np.interp(cut, s, line[:, k]) for k in range(3)])
            live = max(2, int(np.searchsorted(s, end)) + 1)
            v = ops.tubes([p[:live]], radius)[0]
            ring = v[:-2].reshape(live, -1, 3)
            tail = np.repeat(ring[-1:], len(p) - live, axis=0)
            return g.deformed(np.vstack([ring.reshape(-1, 3), tail.reshape(-1, 3), v[-2:]])[g.source], g.colors)
        return {"geometry": grow}
    k = _along(axis)[0]
    lo, hi = float(g.positions[:, k].min()), float(g.positions[:, k].max())

    def wipe(tau: float) -> Geometry:
        if tau >= duration:
            return g
        p = g.positions.copy()
        p[:, k] = np.minimum(p[:, k], lo + (hi - lo) * max(1e-4, float(np.clip(ease(tau / duration), 0, 1))))
        return g.deformed(p)
    return {"geometry": wipe}
