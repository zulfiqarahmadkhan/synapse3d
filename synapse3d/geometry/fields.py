"""Functions of space: signed-distance modelling, sampled volumes and surfaces cut out of them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import permutations
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..core import math3d as m3
from ..core.errors import GeometryOperationError, InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import AutoName
from ..materials.pbr import PBRMaterial
from . import meshops
from .bvh import closest_on_triangles
from .mesh import Geometry, Mesh

if TYPE_CHECKING:
    from ..core.node import SceneNode

Field = Callable[[Array], Array]


def _tetrahedra() -> NDArray[np.int64]:
    """A cube split into six tetrahedra around one diagonal, so that neighbouring cubes match."""
    corner = {(x, y, z): 4 * x + 2 * y + z for x in (0, 1) for y in (0, 1) for z in (0, 1)}
    out = []
    for order in permutations(range(3)):
        p, path = [0, 0, 0], [corner[0, 0, 0]]
        for axis in order:
            p[axis] = 1
            path.append(corner[p[0], p[1], p[2]])
        out.append(path)
    return np.array(out)


_TETS = _tetrahedra()


def march(values: Array, level: float) -> tuple[Array, NDArray[np.int64]]:
    """Surface where a 3D grid crosses ``level``, in grid units. The low side is inside."""
    s = values - level
    s = np.where(s == 0, 1e-12, s).ravel()
    nx, ny, nz = values.shape
    inside = (s < 0).reshape(values.shape)
    total = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.int8)
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1):
                total += inside[x:nx - 1 + x, y:ny - 1 + y, z:nz - 1 + z]
    cells = np.argwhere((total > 0) & (total < 8))
    if not len(cells):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    ids = (cells[:, None] + corners) @ np.array([ny * nz, nz, 1])
    tet = ids[:, _TETS].reshape(-1, 4)
    neg = s[tet] < 0
    k = neg.sum(axis=1)
    tris = []
    order = np.argsort(~neg, axis=1, kind="stable")  # inside corners first
    tet = np.take_along_axis(tet, order, axis=1)
    one, two, three = tet[k == 1], tet[k == 2], tet[k == 3]
    a, b, c, d = one.T
    tris.append(np.stack([[a, b], [a, c], [a, d]]).transpose(2, 0, 1))
    a, b, c, d = three.T
    tris.append(np.stack([[d, a], [d, b], [d, c]]).transpose(2, 0, 1))
    a, b, c, d = two.T
    tris.append(np.stack([[a, c], [a, d], [b, d]]).transpose(2, 0, 1))
    tris.append(np.stack([[a, c], [b, d], [b, c]]).transpose(2, 0, 1))
    pairs = np.concatenate(tris).reshape(-1, 2)
    towards = np.concatenate([one, three, two, two])
    counts = np.concatenate([np.full(len(x), n) for x, n in ((one, 1), (three, 3), (two, 2), (two, 2))])
    pairs.sort(axis=1)
    key = pairs[:, 0] * len(s) + pairs[:, 1]
    _, first, index = np.unique(key, return_index=True, return_inverse=True)
    p, q = pairs[first].T
    w = np.clip(s[p] / (s[p] - s[q]), 1e-4, 1 - 1e-4)[:, None]

    def at(i: NDArray[np.int64]) -> Array:
        return np.column_stack([i // (ny * nz), i // nz % ny, i % nz]).astype(np.float64)

    verts = at(p) * (1 - w) + at(q) * w
    faces = index.reshape(-1, 3)
    corner = at(towards.ravel()).reshape(-1, 4, 3)
    mask = (np.arange(4) < counts[:, None])[..., None]
    out = (corner * ~mask).sum(axis=1) / (4 - counts)[:, None] - (corner * mask).sum(axis=1) / counts[:, None]
    t = verts[faces]
    flip = np.einsum("ij,ij->i", np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), out) < 0
    faces[flip] = faces[flip][:, ::-1]
    return verts, faces


def surface_nets(values: Array) -> tuple[Array, NDArray[np.int64]]:
    """Surface at level 0 with one vertex per crossed cell: fewer, squarer faces than :func:`march`.

    A cell crossed twice can pinch the surface; :func:`march` is used for the whole grid when that happens.
    """
    s = np.where(values == 0, 1e-12, values)
    shape = np.array(s.shape)
    number = np.full(shape - 1, -1)
    quads, points, owners = [], [], []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        lo, hi = np.moveaxis(s, a, 0)[:-1], np.moveaxis(s, a, 0)[1:]
        i = np.argwhere(np.moveaxis((lo < 0) != (hi < 0), 0, a))
        i = i[((i[:, [b, c]] > 0) & (i[:, [b, c]] < shape[[b, c]] - 1)).all(axis=1)]
        end = i.copy()
        end[:, a] += 1
        s0, s1 = s[tuple(i.T)], s[tuple(end.T)]
        p = i.astype(np.float64)
        p[:, a] += s0 / (s0 - s1)
        ring = np.repeat(i[:, None], 4, axis=1)  # the four cells around the edge
        ring[:, [1, 2], b] -= 1
        ring[:, [2, 3], c] -= 1
        ring[s0 > 0] = ring[s0 > 0][:, ::-1]
        quads.append(ring)
        points.append(np.repeat(p, 4, axis=0))
        owners.append(ring.reshape(-1, 3))
    cells = np.concatenate(owners)
    if not len(cells):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    flat = np.ravel_multi_index(tuple(cells.T), number.shape)
    used, index = np.unique(flat, return_inverse=True)
    index = index.reshape(-1)
    where = np.concatenate(points)
    count = np.bincount(index)
    v = np.column_stack([np.bincount(index, where[:, k]) / count for k in range(3)])
    q = index.reshape(-1, 4)
    short = np.linalg.norm(v[q[:, 0]] - v[q[:, 2]], axis=1) <= np.linalg.norm(v[q[:, 1]] - v[q[:, 3]], axis=1)
    f = np.vstack([q[short][:, [0, 1, 2]], q[short][:, [0, 2, 3]], q[~short][:, [1, 2, 3]], q[~short][:, [1, 3, 0]]])
    border = ((v < 1.0) | (v > shape - 2)).any()
    if (meshops.edges(f)[2] > 2).any() or border and (meshops.edges(f)[2] != 2).any():
        return march(values, 0.0)
    return v, f


class Volume:
    """Numbers on a regular 3D grid: a density, temperature, distance or scan. ``values[i, j, k]`` sits at
    ``origin + (i, j, k) * spacing``."""

    def __init__(self, values: Any, origin: VecLike = (0, 0, 0), spacing: float | VecLike = 1.0) -> None:
        self.values = np.asarray(values, dtype=np.float64)
        if self.values.ndim != 3 or min(self.values.shape) < 2 or not np.all(np.isfinite(self.values)):
            raise InvalidParameterError("A volume needs a finite 3D array with at least 2 points per side.",
                                        shape=self.values.shape, suggestion="Pass values[i, j, k].")
        self.origin = m3.vec(origin, 3, "origin")
        self.spacing = m3.vec([spacing] * 3 if np.isscalar(spacing) else spacing, 3, "spacing")
        if np.any(self.spacing <= 0):
            raise InvalidParameterError("Spacing must be positive.", suggestion="Use the distance between grid points.")

    @classmethod
    def from_function(cls, f: Field, low: VecLike = (-1, -1, -1), high: VecLike = (1, 1, 1), resolution: int = 64) -> Volume:
        """Sample ``f(points) -> values`` in a box. ``resolution`` counts cells along the longest side."""
        lo, hi = m3.vec(low, 3, "low"), m3.vec(high, 3, "high")
        step = float((hi - lo).max()) / int(m3.number(resolution, "resolution", minimum=4, maximum=512))
        shape = np.maximum(np.ceil((hi - lo) / step - 1e-9).astype(int), 1) + 1
        grid = lo + np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), axis=-1).reshape(-1, 3) * step
        try:
            values = np.concatenate([np.asarray(f(grid[i:i + 200_000]), dtype=np.float64) for i in range(0, len(grid), 200_000)])
            return cls(values.reshape(shape), lo, step)
        except (TypeError, ValueError) as exc:
            raise InvalidParameterError(f"The field function failed: {exc}",
                                        suggestion="It receives an (n, 3) array and must return n numbers, e.g. "
                                                   "lambda p: (p ** 2).sum(axis=1).") from exc

    @classmethod
    def from_mesh(cls, mesh: Mesh, resolution: int = 48, margin: int = 2) -> Volume:
        """Signed distance to a closed mesh (negative inside) in its local space."""
        v, f = mesh.geometry.welded
        size = float(np.ptp(v, axis=0).max())
        step = size / int(m3.number(resolution, "resolution", minimum=4, maximum=300))
        lo = v.min(axis=0) - (margin + 0.123) * step
        shape = np.ceil((v.max(axis=0) + margin * step - lo) / step).astype(int) + 1
        grid = lo + np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), axis=-1).reshape(-1, 3) * step
        fv, ff = meshops.refine(v, f, 2.5 * step)
        tri = fv[ff]
        near = cKDTree(tri.mean(axis=1)).query(grid, k=min(8, len(tri)))[1].reshape(len(grid), -1)
        dist = np.full(len(grid), np.inf)
        for k in range(near.shape[1]):
            dist = np.minimum(dist, np.linalg.norm(grid - closest_on_triangles(grid, tri[near[:, k]]), axis=1))
        return cls(np.where(_inside(v[f], lo, step, shape).ravel(), -dist, dist).reshape(shape), lo, step)

    @property
    def points(self) -> Array:
        """All grid points as an ``(n, 3)`` array in the order of ``values.ravel()``."""
        axes = (o + s * np.arange(n) for o, s, n in zip(self.origin, self.spacing, self.values.shape, strict=True))
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def sample(self, points: Array) -> Array:
        """Values at any points, blended from the eight grid points around each. Outside, the edge value holds."""
        top = np.array(self.values.shape) - 1
        g = np.clip((np.asarray(points, dtype=np.float64) - self.origin) / self.spacing, 0, top)
        i = np.minimum(g.astype(int), top - 1)
        u = g - i
        out = np.zeros(len(g))
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    w = (u[:, 0] if x else 1 - u[:, 0]) * (u[:, 1] if y else 1 - u[:, 1]) * (u[:, 2] if z else 1 - u[:, 2])
                    out += w * self.values[i[:, 0] + x, i[:, 1] + y, i[:, 2] + z]
        return out

    def gradient(self, points: Array) -> Array:
        """Direction and speed of the steepest rise at any points."""
        h = np.eye(3) * self.spacing / 2
        return np.column_stack([(self.sample(points + h[a]) - self.sample(points - h[a])) / self.spacing[a] for a in range(3)])

    def isosurface(self, level: float = 0.0, material: PBRMaterial | str | None = None, name: str = AutoName("isosurface"),
                   inside: str = "below", closed: bool = True, crease: float = 50.0) -> Mesh:
        """Mesh of the surface where the value equals ``level``. ``inside`` says which side is solid;
        ``closed`` also caps it where it meets the edge of the grid."""
        if inside not in ("below", "above"):
            raise InvalidParameterError(f"Unknown side '{inside}'.", suggestion="Use 'below' or 'above'.")
        if not self.values.min() < level < self.values.max():
            raise GeometryOperationError("No surface: the values never cross the level.", level=level,
                                         lowest=self.values.min(), highest=self.values.max(),
                                         suggestion="Choose a level between the lowest and highest value.")
        s = (self.values - level) * (1 if inside == "below" else -1)
        shift = np.zeros(3)
        if closed:
            s, shift = np.pad(s, 1, constant_values=max(1e-6, float(np.abs(s).max())) * 1e3), np.ones(3)
        v, f = surface_nets(s)
        v = _relax(v, f, Volume(s))
        out = Mesh(Geometry.from_arrays(self.origin + (v - shift) * self.spacing, f, crease=crease), None, name)
        if material is not None:
            out.material = material
        return out

    def slice(self, axis: str = "y", at: float | None = None, colormap: str = "viridis",
              limits: tuple[float, float] | None = None, name: str = AutoName("slice")) -> Mesh:
        """Flat coloured cut through the volume at the coordinate ``at`` (default: the middle)."""
        from .color import colorize

        if axis not in ("x", "y", "z"):
            raise InvalidParameterError(f"Unknown axis '{axis}'.", suggestion="Use 'x', 'y' or 'z'.")
        a = "xyz".index(axis)
        b, c = [k for k in range(3) if k != a]
        end = self.origin + (np.array(self.values.shape) - 1) * self.spacing
        n = [max(2, min(200, 2 * self.values.shape[k])) for k in (b, c)]
        u, w = np.meshgrid(np.linspace(self.origin[b], end[b], n[0]), np.linspace(self.origin[c], end[c], n[1]), indexing="ij")
        p = np.empty((u.size, 3))
        p[:, a] = (self.origin[a] + end[a]) / 2 if at is None else m3.number(at, "at")
        p[:, b], p[:, c] = u.ravel(), w.ravel()
        colors = colorize(self.sample(p), colormap, limits or (float(self.values.min()), float(self.values.max())))
        out = Mesh(Geometry.from_arrays(p, grid_faces(*n), colors), PBRMaterial(roughness=1.0), name)
        return out.set_floating()


def _relax(v: Array, f: NDArray[np.int64], field: Volume) -> Array:
    """Even out thin triangles by sliding vertices along the surface, never further than half a cell."""
    rest = v
    edge = meshops.edges(f)[0]
    n = len(v)
    degree = np.bincount(edge.ravel(), minlength=n)
    caps = (v.min(axis=1) < 1) | (v > np.array(field.values.shape) - 2).any(axis=1)  # on the closing walls
    for _ in range(4):
        total = np.column_stack([np.bincount(edge[:, 0], v[edge[:, 1], a], n) + np.bincount(edge[:, 1], v[edge[:, 0], a], n) for a in range(3)])
        g = field.gradient(v)
        length = np.maximum(np.einsum("ij,ij->i", g, g), 1e-12)
        d = total / degree[:, None] - v
        d -= g * (np.einsum("ij,ij->i", d, g) / length)[:, None]
        step = v + 0.7 * d
        g = field.gradient(step)
        length = np.maximum(np.einsum("ij,ij->i", g, g), 1e-12)
        step -= g * np.clip(field.sample(step) / length, -1, 1)[:, None]
        v = np.where(caps[:, None], rest, rest + np.clip(step - rest, -0.5, 0.5))
    return v


def grid_faces(n: int, m: int) -> NDArray[np.int64]:
    """Two triangles for each cell of an ``n x m`` point grid."""
    i = np.arange(n * m).reshape(n, m)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return np.vstack([np.column_stack([a, d, c]), np.column_stack([a, c, b])])


def _inside(tri: Array, lo: Array, step: float, shape: Any) -> NDArray[Any]:
    """Which grid points lie in a closed mesh, by counting surface crossings along each Z line."""
    nx, ny, nz = shape
    crossings = np.zeros((nx, ny, nz + 1), dtype=np.int32)
    g = (tri - lo) / step
    g[..., :2] += (1.37e-7, 2.71e-7)  # keep grid lines off the mesh edges
    for t in g:
        x0, x1 = max(0, int(np.ceil(t[:, 0].min()))), min(nx - 1, int(np.floor(t[:, 0].max())))
        y0, y1 = max(0, int(np.ceil(t[:, 1].min()))), min(ny - 1, int(np.floor(t[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = t
        det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(det) < 1e-14:
            continue
        x, y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1), indexing="ij")
        u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / det
        v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / det
        hit = (u >= 0) & (v >= 0) & (u + v <= 1)
        z = np.clip(np.ceil(u * az + v * bz + (1 - u - v) * cz), 0, nz).astype(int)
        np.add.at(crossings, (x[hit], y[hit], z[hit]), 1)
    return np.cumsum(crossings, axis=2)[:, :, :nz] % 2 == 1


# --- modelling with distances -------------------------------------------------------------------------------


def _soft_min(a: Array, b: Array, k: float) -> Array:
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4


class SDF:
    """Shape described by its distance function, for soft, organic forms that polygons cannot blend.

    Combine with ``|`` (union), ``-`` (cut) and ``&`` (overlap), or :meth:`blend` to melt shapes together, then
    call :meth:`mesh`. ``f`` takes an ``(n, 3)`` array and returns ``n`` distances, negative inside.
    """

    def __init__(self, f: Field, low: VecLike = (-1, -1, -1), high: VecLike = (1, 1, 1)) -> None:
        self.f, self.low, self.high = f, m3.vec(low, 3, "low"), m3.vec(high, 3, "high")

    def __call__(self, points: Any) -> Array:
        return self.f(np.atleast_2d(np.asarray(points, dtype=np.float64)))

    @classmethod
    def sphere(cls, radius: float = 0.5, center: VecLike = (0, 0, 0)) -> SDF:
        """Ball."""
        return cls.ellipsoid((radius,) * 3, center)

    @classmethod
    def ellipsoid(cls, radii: VecLike, center: VecLike = (0, 0, 0)) -> SDF:
        """Stretched ball."""
        r, c = m3.vec(radii, 3, "radii"), m3.vec(center, 3, "center")
        if np.any(r <= 0):
            raise InvalidParameterError("Radii must be positive.", radii=r, suggestion="Use sizes in metres.")

        def f(p: Array) -> Array:
            q = (p - c) / r
            a = np.linalg.norm(q, axis=1)
            return a * (a - 1) / np.maximum(np.linalg.norm(q / r, axis=1), 1e-9) if np.ptp(r) else (a - 1) * r[0]
        return cls(f, c - r, c + r)

    @classmethod
    def box(cls, size: VecLike = (1, 1, 1), center: VecLike = (0, 0, 0), radius: float = 0.0) -> SDF:
        """Box with corners rounded by ``radius``."""
        h, c = m3.vec(size, 3, "size") / 2, m3.vec(center, 3, "center")
        r = m3.number(radius, "radius", minimum=0, maximum=float(h.min()))

        def f(p: Array) -> Array:
            q = np.abs(p - c) - h + r
            return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - r
        return cls(f, c - h, c + h)

    @classmethod
    def capsule(cls, start: VecLike, end: VecLike, radius: float = 0.1, end_radius: float | None = None) -> SDF:
        """Rounded rod between two points, thinning or widening to ``end_radius``."""
        a, b = m3.vec(start, 3, "start"), m3.vec(end, 3, "end")
        r0 = m3.number(radius, "radius", above=0)
        r1 = r0 if end_radius is None else m3.number(end_radius, "end_radius", above=0)
        d = b - a
        n = max(float(d @ d), 1e-18)

        def f(p: Array) -> Array:
            u = np.clip((p - a) @ d / n, 0, 1)
            return np.linalg.norm(p - a - u[:, None] * d, axis=1) - (r0 + (r1 - r0) * u)
        return cls(f, np.minimum(a - r0, b - r1), np.maximum(a + r0, b + r1))

    @classmethod
    def torus(cls, radius: float = 0.4, tube: float = 0.1, center: VecLike = (0, 0, 0)) -> SDF:
        """Ring lying flat."""
        c = m3.vec(center, 3, "center")

        def f(p: Array) -> Array:
            q = p - c
            return np.hypot(np.hypot(q[:, 0], q[:, 2]) - radius, q[:, 1]) - tube
        r = np.array([radius + tube, tube, radius + tube])
        return cls(f, c - r, c + r)

    @classmethod
    def from_mesh(cls, mesh: Mesh, resolution: int = 48) -> SDF:
        """Use a closed mesh as a distance shape, so it can be blended."""
        volume = Volume.from_mesh(mesh, resolution, margin=3)
        top = volume.origin + (np.array(volume.values.shape) - 1) * volume.spacing

        def f(p: Array) -> Array:
            return volume.sample(p) + np.linalg.norm(p - np.clip(p, volume.origin, top), axis=1)
        return cls(f, volume.origin, top)

    def blend(self, *others: SDF, softness: float = 0.1) -> SDF:
        """Union whose joints melt together over ``softness`` metres."""
        k = m3.number(softness, "softness", minimum=0)
        shapes = (self, *others)

        def f(p: Array) -> Array:
            out = shapes[0].f(p)
            for s in shapes[1:]:
                out = _soft_min(out, s.f(p), k)
            return out
        pad = k / 4
        return SDF(f, np.min([s.low for s in shapes], axis=0) - pad, np.max([s.high for s in shapes], axis=0) + pad)

    def cut(self, other: SDF, softness: float = 0.0) -> SDF:
        """Remove ``other``, rounding the new edge by ``softness``."""
        return SDF(lambda p: -_soft_min(-self.f(p), other.f(p), softness), self.low, self.high)

    def __or__(self, other: SDF) -> SDF:
        return self.blend(other, softness=0)

    def __sub__(self, other: SDF) -> SDF:
        return self.cut(other)

    def __and__(self, other: SDF) -> SDF:
        return SDF(lambda p: np.maximum(self.f(p), other.f(p)), np.maximum(self.low, other.low), np.minimum(self.high, other.high))

    def move(self, offset: VecLike) -> SDF:
        """Shift."""
        d = m3.vec(offset, 3, "offset")
        return SDF(lambda p: self.f(p - d), self.low + d, self.high + d)

    def turn(self, x: float = 0, y: float = 0, z: float = 0) -> SDF:
        """Rotate about the origin."""
        r = m3.quat_to_matrix(m3.quat_from_euler((x, y, z)))
        corners = np.array([[a, b, c] for a in (self.low[0], self.high[0]) for b in (self.low[1], self.high[1])
                            for c in (self.low[2], self.high[2])]) @ r.T
        return SDF(lambda p: self.f(p @ r), corners.min(axis=0), corners.max(axis=0))

    def shell(self, thickness: float) -> SDF:
        """Hollow skin of the given thickness."""
        t = m3.number(thickness, "thickness", above=0) / 2
        return SDF(lambda p: np.abs(self.f(p)) - t, self.low - t, self.high + t)

    def repeat(self, count: Sequence[int], step: VecLike) -> SDF:
        """Grid of copies: ``count`` along x, y and z, ``step`` metres apart."""
        n, d = m3.vec(count, 3, "count"), m3.vec(step, 3, "step")
        safe = np.where(d == 0, 1, d)

        def f(p: Array) -> Array:
            return self.f(p - d * np.clip(np.round(p / safe), 0, n - 1))
        return SDF(f, self.low, self.high + d * (n - 1))

    def mesh(self, resolution: int = 64, material: PBRMaterial | str | None = None, name: str = AutoName("sdf"), crease: float = 50.0) -> Mesh:
        """Turn the shape into a normal closed mesh. ``resolution`` counts cells along the longest side."""
        if np.any(self.high <= self.low):
            raise GeometryOperationError("The shapes do not overlap, so nothing is left.", suggestion="Move them closer.")
        pad = float((self.high - self.low).max()) * 1.5 / resolution
        volume = Volume.from_function(self.f, self.low - pad, self.high + pad, resolution)
        return volume.isosurface(0.0, material, name, crease=crease)


def distance_to(node: SceneNode, resolution: int = 32) -> Field:
    """World-space distance function of a mesh at its current place (used by soft bodies)."""
    shapes = []
    for mesh in node.meshes():
        inverse = np.linalg.inv(mesh.world_matrix)
        k = float(np.cbrt(abs(np.linalg.det(mesh.world_matrix[:3, :3]))))
        shapes.append((SDF.from_mesh(mesh, resolution), inverse, k))
    if not shapes:
        raise InvalidParameterError(f"'{node.name}' has no shape.", suggestion="Pass a mesh or a group of meshes.")

    def f(p: Array) -> Array:
        out = np.full(len(p), np.inf)
        for s, inv, k in shapes:
            out = np.minimum(out, s.f(m3.transform_points(inv, p)) * k)
        return out
    return f


__all__ = ["SDF", "Volume", "distance_to", "march"]
