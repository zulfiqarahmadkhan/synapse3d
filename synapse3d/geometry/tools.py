"""Shape tools every mesh has: bend, smooth, simplify, repair, measure, colour by data."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ..core import math3d as m3
from ..core.errors import GeometryOperationError, InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import AutoName
from . import meshops as ops
from .bvh import ray_cast
from .color import colorize

if TYPE_CHECKING:
    from ..core.node import SceneNode
    from ..materials.pbr import PBRMaterial
    from .mesh import Geometry, Mesh


class Hit(NamedTuple):
    """Where a ray met a mesh, in world space."""

    point: Array
    distance: float
    normal: Array


def _along(axis: str) -> tuple[int, int, int]:
    if axis not in ("x", "y", "z"):
        raise InvalidParameterError(f"Unknown axis '{axis}'.", suggestion="Use 'x', 'y' or 'z'.")
    k = "xyz".index(axis)
    return k, (k + 1) % 3, (k + 2) % 3


class MeshTools:
    """Methods of :class:`Mesh` that reshape or measure. Reshaping returns a new detached mesh, like booleans."""

    if TYPE_CHECKING:
        geometry: Geometry
        material: PBRMaterial
        world_matrix: Array

    def _with(self, geometry: Geometry) -> Mesh:
        from .mesh import Mesh

        source: Any = self
        out = Mesh(geometry, self.material)
        out._name, out._explicit_name = source._name, source._explicit_name
        out._sockets = {k: v.copy() for k, v in source._sockets.items()}
        out._set_world(self.world_matrix)
        out.fixed, out.allow_floating = source.fixed, source.allow_floating
        return out

    def _rebuild(self, v: Array, f: Any, crease: float = 40.0) -> Mesh:
        from .mesh import Geometry

        return self._with(Geometry.from_arrays(v, f, crease=crease))

    # --- bending and bulging -----------------------------------------------------------------------------

    def reshape(self, f: Callable[[Array], Array], detail: float = 0.03, crease: float = 40.0) -> Mesh:
        """Move every point with ``f(points) -> points`` (local ``n x 3`` arrays).

        Faces are first split until no edge is longer than ``detail`` times the object's size.
        """
        v, faces = self.geometry.welded
        size = float(np.ptp(v, axis=0).max())
        v, faces = ops.refine(v, faces, m3.number(detail, "detail", above=0) * size)
        try:
            new = np.asarray(f(v.copy()), dtype=np.float64)
        except (TypeError, ValueError, IndexError) as exc:
            raise GeometryOperationError(f"The reshape function failed: {exc}",
                                         suggestion="It receives an (n, 3) array and must return one.") from exc
        if new.shape != v.shape or not np.all(np.isfinite(new)):
            raise GeometryOperationError("A reshape function must return one finite point per input point.",
                                         expected=v.shape, got=new.shape, suggestion="Return an array of the same shape.")
        return self._rebuild(new, faces, crease)

    def twist(self, angle: float, axis: str = "y") -> Mesh:
        """Turn one end by ``angle`` degrees relative to the other."""
        k, i, j = _along(axis)
        total = np.radians(m3.number(angle, "angle"))

        def f(p: Array) -> Array:
            u = (p[:, k] - p[:, k].min()) / np.ptp(p[:, k]) - 0.5
            c, s = np.cos(total * u), np.sin(total * u)
            p[:, i], p[:, j] = c * p[:, i] - s * p[:, j], s * p[:, i] + c * p[:, j]
            return p
        return self.reshape(f)

    def bend(self, angle: float, axis: str = "y", toward: str = "x") -> Mesh:
        """Curve the ``axis`` direction into an arc of ``angle`` degrees that leans ``toward`` another axis."""
        k = _along(axis)[0]
        t = _along(toward)[0]
        total = np.radians(m3.number(angle, "angle", minimum=-360, maximum=360))
        if t == k:
            raise InvalidParameterError("bend needs two different axes.", suggestion="e.g. axis='y', toward='x'.")
        if abs(total) < 1e-9:
            return self.reshape(lambda p: p)

        def f(p: Array) -> Array:
            lo = p[:, k].min()
            r = np.ptp(p[:, k]) / total
            a = (p[:, k] - lo) / r
            d = r - p[:, t]
            p[:, k], p[:, t] = lo + d * np.sin(a), r - d * np.cos(a)
            return p
        return self.reshape(f)

    def taper(self, top: float = 0.5, axis: str = "y") -> Mesh:
        """Scale the cross-section smoothly from 1 at the low end to ``top`` at the high end."""
        k, i, j = _along(axis)
        end = m3.number(top, "top", above=0)

        def f(p: Array) -> Array:
            u = (p[:, k] - p[:, k].min()) / np.ptp(p[:, k])
            p[:, [i, j]] *= (1 + (end - 1) * u)[:, None]
            return p
        return self.reshape(f)

    def displace(self, amount: float | Callable[[Array], Array] = 0.05, scale: float = 0.3, seed: int = 0,
                 detail: float = 0.02) -> Mesh:
        """Push the surface along its normals: by smooth noise up to ``amount`` with bumps ``scale`` metres wide,
        or by ``amount(points) -> distances``."""
        v, f = self.geometry.welded
        v, f = ops.refine(v, f, detail * float(np.ptp(v, axis=0).max()))
        n = ops.vertex_normals(v, f)
        d = np.asarray(amount(v)) if callable(amount) else m3.number(amount, "amount") * noise(v / scale, seed)
        return self._rebuild(v + n * d[:, None], f, 60.0)

    def inflate(self, distance: float) -> Mesh:
        """Move the whole surface outward (or inward when negative) by ``distance`` metres."""
        d = m3.number(distance, "distance")
        v, f = self.geometry.welded
        return self._rebuild(v + ops.vertex_normals(v, f) * d, f)

    # --- mesh quality ------------------------------------------------------------------------------------

    def grow_fur(self, length: float = 0.03, density: float = 60_000, **options: Any) -> Mesh:
        """Cover this mesh with fur that moves with it; returns the fur. Options: ``width color tips comb curl seed avoid``."""
        from .grow import grow_fur

        return grow_fur(self, length, density, **options)  # type: ignore[arg-type]

    def smooth(self, iterations: int = 10, strength: float = 0.5) -> Mesh:
        """Iron out bumps while keeping the volume."""
        v, f = self.geometry.welded
        n = int(m3.number(iterations, "iterations", minimum=1, maximum=1000))
        return self._rebuild(ops.smooth(v, f, n, m3.number(strength, "strength", above=0, maximum=0.9)), f, 80.0)

    def subdivision_surface(self, levels: int = 2) -> Mesh:
        """Turn a rough cage into a smooth form (Loop subdivision). It works on open meshes too."""
        v, f = self.geometry.welded
        for _ in range(int(m3.number(levels, "levels", minimum=1, maximum=5))):
            v, f = ops.loop_subdivide(v, f)
        return self._rebuild(v, f, 80.0)

    def simplify(self, faces: int | None = None, ratio: float = 0.5) -> Mesh:
        """Use fewer triangles while staying close to the shape. Give a ``faces`` count or a ``ratio``."""
        v, f = self.geometry.welded
        want = int(m3.number(faces, "faces", minimum=4)) if faces is not None else max(4, int(len(f) * m3.number(ratio, "ratio", above=0, maximum=1)))
        return self._rebuild(*ops.simplify(v, f, want))

    def repair(self, fill_holes: bool = True) -> Mesh:
        """Weld seams, remove broken faces, turn all faces outward and close holes."""
        return self._rebuild(*ops.repair(*self.geometry.welded, fill_holes=fill_holes))

    def remesh(self, resolution: int = 48) -> Mesh:
        """Rebuild a closed mesh from evenly sized triangles. Details thinner than one cell are lost."""
        from .fields import Volume

        self._closed("remesh")
        source: Any = self
        v, f = Volume.from_mesh(source, resolution).isosurface().geometry.welded
        return self._rebuild(v, f)

    def split_parts(self) -> list[Mesh]:
        """Separate pieces that are not connected, largest first."""
        parts = [self._rebuild(v, f) for v, f in ops.split_parts(*self.geometry.welded)]
        for i, p in enumerate(parts):
            p._name = f"{p._name}_part{i + 1}"
        return parts

    def _closed(self, verb: str) -> None:
        if not self.geometry.watertight:
            raise GeometryOperationError(f"'{getattr(self, 'name', 'mesh')}' is open, so {verb} is undefined.",
                                         suggestion="Close it first with mesh.repair().")

    # --- measuring ---------------------------------------------------------------------------------------

    def mass_properties(self) -> ops.MassProperties:
        """Volume, area, centre of mass and inertia in local space, for a density of 1."""
        self._closed("mass_properties")
        return ops.mass_properties(*self.geometry.welded)

    def curvature(self, kind: str = "mean") -> Array:
        """How strongly the surface bends at each shared vertex (``geometry.welded``): ``"mean"`` or ``"gaussian"``."""
        if kind not in ("mean", "gaussian"):
            raise InvalidParameterError(f"Unknown curvature '{kind}'.", suggestion="Use 'mean' or 'gaussian'.")
        return ops.curvature(*self.geometry.welded)[kind == "gaussian"]

    def sample_points(self, count: int = 1000, seed: int = 0) -> tuple[Array, Array]:
        """Random points spread evenly over the surface in world space, with normals."""
        n = int(m3.number(count, "count", minimum=1))
        v, f = self.geometry.welded
        p, normal, _ = ops.sample(m3.transform_points(self.world_matrix, v), f, n, seed)
        return p, normal

    def section(self, axis: str = "y", at: float = 0.0) -> list[Array]:
        """World-space outlines where a plane cuts the mesh, as polylines."""
        k = _along(axis)[0]
        v, f = self.geometry.welded
        w = m3.transform_points(self.world_matrix, v)
        return ops.section(w, f, w[:, k], m3.number(at, "at"))

    def ray_cast(self, origin: VecLike, direction: VecLike) -> Hit | None:
        """First point a world-space ray meets, or ``None``."""
        o, d = m3.vec(origin, 3, "origin"), m3.normalize(m3.vec(direction, 3, "direction"))
        v, f = self.geometry.welded
        tri = m3.transform_points(self.world_matrix, v)[f]
        t, i = ray_cast(tri, o[None], d[None])
        if i[0] < 0:
            return None
        a, b, c = tri[i[0]]
        return Hit(o + d * t[0], float(t[0]), m3.normalize(np.cross(b - a, c - a)))

    # --- colour ------------------------------------------------------------------------------------------

    def color_by(self, values: Any = "y", colormap: str | tuple[Any, ...] | list[Any] = "viridis",
                 limits: tuple[float, float] | None = None) -> Any:
        """Paint the surface by numbers and return ``self``.

        ``values`` is ``"x"``/``"y"``/``"z"`` (local position), ``"curvature"``, a function of the points, or one
        number per shared vertex (``geometry.welded``).
        """
        g = self.geometry
        v = g.welded[0]
        if isinstance(values, str):
            if values == "curvature":
                data = self.curvature()
                limits = limits or (float(np.percentile(data, 3)), float(np.percentile(data, 97)))
            else:
                data = v[:, _along(values)[0]]
        else:
            data = np.asarray(values(v) if callable(values) else values, dtype=np.float64)
        if data.shape != (len(v),):
            raise InvalidParameterError("color_by needs one number per shared vertex.", expected=len(v), got=data.shape,
                                        suggestion="Compute values from mesh.geometry.welded[0], or pass a function.")
        self.geometry = g.colored(g.lift(colorize(data, colormap, limits)))
        return self

    def contour_lines(self, values: Any = "y", count: int = 10, radius: float = 0.004, material: Any = "#111827",
                      name: str = AutoName("contours")) -> Mesh:
        """Thin tubes along lines of equal value on the surface, like a map's height lines."""
        from .mesh import Geometry, Mesh

        v, f = self.geometry.welded
        data = v[:, _along(values)[0]] if isinstance(values, str) else np.asarray(values(v) if callable(values) else values)
        n = int(m3.number(count, "count", minimum=1, maximum=500))
        levels = np.linspace(data.min(), data.max(), n + 2)[1:-1]
        lines = [line for level in levels for line in ops.section(v, f, data, level)]
        tv, tf, _, _ = ops.tubes(lines, m3.number(radius, "radius", above=0), 6)
        out = Mesh(Geometry.from_arrays(tv, tf, crease=80), None, name)
        out.material = material
        out._set_world(self.world_matrix)
        return out.set_ghost()


def noise(p: Array, seed: int = 0, octaves: int = 3) -> Array:
    """Smooth 3D noise in about -1..1, one bump per unit of length."""
    out, weight = np.zeros(len(p)), 0.0
    for o in range(octaves):
        q = p * 2 ** o + 17.3 * o
        i = np.floor(q).astype(np.int64)
        u = q - i
        u = u * u * u * (u * (u * 6 - 15) + 10)
        layer = np.zeros(len(p))
        for c in range(8):
            d = np.array([c >> 2 & 1, c >> 1 & 1, c & 1])
            h = (i + d).astype(np.uint64) @ np.array([73856093, 19349663, 83492791], dtype=np.uint64) + np.uint64(seed * 2654435761 % 2 ** 32)
            h = (h ^ (h >> np.uint64(13))) * np.uint64(1274126177)
            value = ((h ^ (h >> np.uint64(16))) % np.uint64(65536)).astype(np.float64) / 32767.5 - 1
            layer += value * np.prod(np.where(d, u, 1 - u), axis=1)
        out += layer / 2 ** o
        weight += 1 / 2 ** o
    return out / weight * 1.4


def drape(node: SceneNode) -> tuple[Array, Any]:
    """World-space vertices and faces of everything under ``node``, as one mesh."""
    vs, fs, n = [], [], 0
    for m in node.meshes():
        v, f = m.geometry.welded
        vs.append(m3.transform_points(m.world_matrix, v))
        fs.append(f + n)
        n += len(v)
    return np.vstack(vs), np.vstack(fs)
