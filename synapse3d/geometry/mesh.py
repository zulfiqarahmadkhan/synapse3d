"""Geometry (render mesh plus exact solid) and the Mesh node."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import Any, Self

import manifold3d as mf
import numpy as np
from numpy.typing import NDArray

from ..core import math3d as m3
from ..core.errors import GeometryOperationError, SynapseError
from ..core.math3d import Array, VecLike
from ..core.node import SceneNode
from ..materials.pbr import PBRMaterial
from .tools import MeshTools

Solid = Any  # manifold3d.Manifold


@contextmanager
def guard(operation: str, suggestion: str) -> Iterator[None]:
    """Turn any failure inside the native geometry libraries into a GeometryOperationError."""
    try:
        yield
    except SynapseError:
        raise
    except Exception as exc:
        raise GeometryOperationError(f"{operation} failed: {exc}", suggestion=suggestion) from exc


def check_solid(solid: Solid, operation: str, suggestion: str) -> Solid:
    """Raise unless ``solid`` is a valid, non-empty solid."""
    with guard(operation, suggestion):
        status = solid.status()
        if status != mf.Error.NoError:
            raise GeometryOperationError(f"{operation} produced an invalid solid ({status}).", suggestion=suggestion)
        if solid.is_empty():
            raise GeometryOperationError(f"{operation} produced an empty solid.", suggestion=suggestion)
    return solid


def solid_from_arrays(vertices: Array, faces: NDArray[Any], operation: str, suggestion: str) -> Solid:
    """Build a solid from a closed triangle mesh."""
    with guard(operation, suggestion):
        mesh = mf.Mesh64(np.ascontiguousarray(vertices, dtype=np.float64),
                         np.ascontiguousarray(faces, dtype=np.uint64))
        solid = mf.Manifold(mesh)
        if solid.volume() < 0:
            solid = mf.Manifold(mf.Mesh64(np.ascontiguousarray(vertices, dtype=np.float64),
                                          np.ascontiguousarray(faces[:, ::-1], dtype=np.uint64)))
    return check_solid(solid, operation, suggestion)


def _shade(verts: Array, faces: NDArray[np.int64], crease: float) -> tuple[Array, NDArray[np.int64], Array, Array, NDArray[np.int64]]:
    """Split vertices at creases; compute smooth normals and metric box-projected UVs (1 unit = 1 metre).

    The last result says which input vertex each output vertex came from.
    """
    tri = verts[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    fn = cross / np.maximum(area, 1e-300)[:, None]
    fn[area < 1e-18] = 0
    corner_v = faces.ravel()
    corner_f = np.repeat(np.arange(len(faces)), 3)
    e1 = np.roll(tri, -1, axis=1) - tri
    e2 = np.roll(tri, 1, axis=1) - tri
    cosang = np.einsum("ijk,ijk->ij", e1, e2) / np.maximum(
        np.linalg.norm(e1, axis=2) * np.linalg.norm(e2, axis=2), 1e-300)
    weight = np.arccos(np.clip(cosang, -1, 1)).ravel()

    order = np.argsort(corner_v, kind="stable")
    counts = np.bincount(corner_v, minlength=len(verts))
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    k = counts[corner_v[order]]
    i = np.repeat(np.arange(len(order)), k)
    offset = np.arange(len(i)) - np.repeat(np.concatenate([[0], np.cumsum(k)[:-1]]), k)
    ci, cj = order[i], order[start[corner_v[order]][i] + offset]
    near = np.einsum("ij,ij->i", fn[corner_f[ci]], fn[corner_f[cj]]) > np.cos(np.radians(crease))
    ci, cj = ci[near], cj[near]
    normals = np.zeros((len(corner_v), 3))
    contrib = fn[corner_f[cj]] * weight[cj][:, None]
    for a in range(3):
        normals[:, a] = np.bincount(ci, weights=contrib[:, a], minlength=len(corner_v))
    length = np.linalg.norm(normals, axis=1)
    flat = length < 1e-12
    normals[flat] = fn[corner_f[flat]]
    normals[np.linalg.norm(normals, axis=1) < 1e-12] = (0, 1, 0)
    normals /= np.linalg.norm(normals, axis=1)[:, None]

    axis = np.argmax(np.abs(fn), axis=1)[corner_f]
    key = np.column_stack([corner_v, axis, np.round(normals * 4096).astype(np.int64)])
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    p = verts[corner_v[first]]
    ax = axis[first]
    uv = np.where((ax == 0)[:, None], p[:, [2, 1]], np.where((ax == 1)[:, None], p[:, [0, 2]], p[:, [0, 1]]))
    return p, inverse.reshape(-1, 3), normals[first], uv, corner_v[first]


class Geometry:
    """Immutable triangle mesh with normals and UVs, backed by a solid used for booleans and contact tests.

    ``source`` maps each drawn vertex to the shared vertex it came from: corners are split where edges are hard.
    ``colors`` holds optional sRGB colours per drawn vertex. ``base`` is the undeformed geometry with the same faces.
    """

    def __init__(self, positions: Array, faces: NDArray[np.int64], normals: Array | None, uvs: Array,
                 source: NDArray[np.int64], solid: Solid | None = None, watertight: bool = True,
                 colors: Array | None = None, base: Geometry | None = None) -> None:
        self.positions, self.faces, self.uvs, self.source = positions, faces, uvs, source
        self._normals, self._solid = normals, solid
        self.watertight = watertight
        self.colors = colors
        self.base: Geometry = base or self

    def __deepcopy__(self, memo: dict[int, Any]) -> Geometry:
        return self  # immutable, safe to share between clones

    @cached_property
    def normals(self) -> Array:
        """Unit normals per drawn vertex."""
        if self._normals is not None:
            return self._normals
        group = self.base._smooth_groups
        tri = self.positions[self.faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        corner = group[self.faces]
        n = int(group.max()) + 1
        total = np.column_stack([sum(np.bincount(corner[:, k], cross[:, a], n) for k in range(3)) for a in range(3)])
        length = np.linalg.norm(total, axis=1)
        total[length < 1e-20] = (0, 1, 0)
        return (total / np.where(length < 1e-20, 1, length)[:, None])[group]

    @cached_property
    def _smooth_groups(self) -> NDArray[np.int64]:
        """Drawn vertices that share a point and a normal get the same number."""
        key = np.column_stack([self.source, np.round(self.normals * 1024).astype(np.int64)])
        return np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)

    @cached_property
    def solid(self) -> Solid:
        """Closed solid for booleans and contact tests; open or broken meshes use their convex hull."""
        if self._solid is not None:
            return self._solid
        verts, faces = self.welded
        if self.watertight:
            try:
                return solid_from_arrays(verts, faces, "Geometry", "Use mesh.repair().")
            except GeometryOperationError:
                pass
        hull = mf.Manifold.hull_points(verts)
        if hull.is_empty():  # flat or empty: give it a sliver of thickness
            box = np.array([verts.min(axis=0) - 1e-4, verts.max(axis=0) + 1e-4])
            hull = mf.Manifold.cube(tuple(box[1] - box[0])).translate(tuple(box[0]))
        return hull

    @cached_property
    def welded(self) -> tuple[Array, NDArray[np.int64]]:
        """Shared vertices and faces, without the splits made for shading."""
        used, first, index = np.unique(self.source, return_index=True, return_inverse=True)
        return self.positions[first], index.reshape(-1)[self.faces]

    def lift(self, values: Any) -> Array:
        """Spread values given per shared vertex (the order of ``welded``) to the drawn vertices."""
        return np.asarray(values)[np.unique(self.source, return_inverse=True)[1].reshape(-1)]

    def deformed(self, positions: Array, colors: Array | None = None) -> Geometry:
        """Same faces at new ``positions`` (one per drawn vertex). Normals are recomputed when needed."""
        p = np.asarray(positions, dtype=np.float64)
        if p.shape != self.positions.shape or not np.all(np.isfinite(p)):
            raise GeometryOperationError("A deformation must return one finite (x, y, z) for every vertex.",
                                         expected=self.positions.shape, got=p.shape,
                                         suggestion="Return an array with the same shape as the points you receive.")
        return Geometry(p, self.faces, None, self.uvs, self.source, None, self.watertight,
                        self.colors if colors is None else colors, self.base)

    def colored(self, colors: Array | None) -> Geometry:
        """Same shape with an sRGB colour (0..1) per drawn vertex."""
        return Geometry(self.positions, self.faces, self.normals, self.uvs, self.source, self._solid, self.watertight, colors)

    @classmethod
    def from_arrays(cls, verts: Any, faces: Any, colors: Any = None, crease: float = 40.0,
                    watertight: bool | None = None) -> Geometry:
        """Any triangle mesh, open or closed. ``colors`` is one sRGB colour per vertex."""
        v, f = np.asarray(verts, dtype=np.float64).reshape(-1, 3), np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        if not len(f) or not np.all(np.isfinite(v)) or f.min() < 0 or f.max() >= len(v):
            raise GeometryOperationError("The mesh is empty or has invalid vertices.", vertices=len(v), faces=len(f),
                                         suggestion="Pass finite vertices and faces that index into them.")
        if watertight is None:
            half = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
            watertight = bool(np.all(np.unique(half[:, 0] * len(v) + half[:, 1], return_counts=True)[1] % 2 == 0))
        p, idx, normals, uv, source = _shade(v, f, crease)
        c = None if colors is None else np.asarray(colors, dtype=np.float64)[source]
        return cls(p, idx, normals, uv, source, None, watertight, c)

    @classmethod
    def from_solid(cls, solid: Solid, crease: float = 40.0) -> Geometry:
        """Triangulate a solid. Edges sharper than ``crease`` degrees stay hard."""
        mesh = solid.to_mesh64()
        verts = np.array(mesh.vert_properties[:, :3], dtype=np.float64)
        faces = np.array(mesh.tri_verts, dtype=np.int64)
        if len(mesh.merge_from_vert):
            remap = np.arange(len(verts))
            remap[np.asarray(mesh.merge_from_vert, dtype=np.int64)] = np.asarray(mesh.merge_to_vert, dtype=np.int64)
            faces = remap[faces]
        return cls(*_shade(verts, faces, crease), solid)

    @classmethod
    def from_surface(cls, verts: Array, faces: NDArray[np.int64], solid: Solid, crease: float = 40.0) -> Geometry:
        """Open surface for display with a separate closed ``solid`` for contact tests."""
        return cls(*_shade(verts, faces, crease), solid, watertight=False)

    @cached_property
    def hull_vertices(self) -> Array:
        """Vertices of the convex hull; enough for exact bounds under any transform."""
        if len(self.positions) <= 8:
            return self.positions
        hull = mf.Manifold.hull_points(self.positions)
        if hull.is_empty():
            return self.positions
        return np.array(hull.to_mesh64().vert_properties[:, :3], dtype=np.float64)

    @cached_property
    def convex(self) -> bool:
        """True when the solid equals its convex hull."""
        hull = self.solid.hull().volume()
        return bool(abs(hull - self.solid.volume()) <= 1e-6 * hull)

    @cached_property
    def solid_hull_vertices(self) -> Array:
        """Convex hull vertices of the contact solid."""
        return np.array(self.solid.hull().to_mesh64().vert_properties[:, :3], dtype=np.float64)

    @property
    def volume(self) -> float:
        """Volume in cubic metres."""
        return float(self.solid.volume())


class Mesh(MeshTools, SceneNode):
    """A visible object: geometry plus a material.

    Boolean and modifier methods never change the original. They return a new detached mesh that keeps the
    first operand's placement, material and name.
    """

    kind = "mesh"

    def __init__(self, geometry: Geometry, material: PBRMaterial | None = None, name: str | None = None) -> None:
        super().__init__(name)
        self._base["geometry"] = geometry
        self.material = material if material is not None else PBRMaterial()
        self.cast_shadow = True
        self.receive_shadow = True

    @property
    def geometry(self) -> Geometry:
        """Shape at the scene's current time."""
        return self._get("geometry")

    @geometry.setter
    def geometry(self, value: Geometry) -> None:
        self._set("geometry", value)

    @property
    def material(self) -> PBRMaterial:
        """Surface material. Assigning a colour such as ``"tomato"`` makes a plastic of that colour."""
        return self._get("material")

    @material.setter
    def material(self, value: PBRMaterial | str | tuple[float, float, float]) -> None:
        self._set("material", value if isinstance(value, PBRMaterial) else PBRMaterial.plastic(value))

    @classmethod
    def load(cls, path: str | Path, material: PBRMaterial | None = None, name: str | None = None) -> Mesh:
        """Load ``.glb``, ``.obj``, ``.stl`` or ``.ply``. Open meshes use their convex hull for contact tests."""
        import trimesh

        hint = "Check the path and that the file is a readable .glb, .obj, .stl or .ply."
        with guard(f"Loading '{path}'", hint):
            tm = trimesh.load(str(path), force="mesh")
            tm.merge_vertices(merge_tex=True, merge_norm=True)
            verts, faces = np.asarray(tm.vertices, dtype=np.float64), np.asarray(tm.faces, dtype=np.int64)
        name = name or Path(path).stem
        if tm.is_watertight:
            try:
                return cls(Geometry.from_solid(solid_from_arrays(verts, faces, "Import", hint)), material, name)
            except GeometryOperationError:
                pass  # closed but self-intersecting: fall back to the hull
        hull = check_solid(mf.Manifold.hull_points(verts), "Import", "The file has no volume; give it thickness.")
        return cls(Geometry.from_surface(verts, faces, hull), material, name)

    def with_material(self, material: PBRMaterial) -> Self:
        """Set the material and return ``self``."""
        self.material = material
        return self

    @property
    def world_solid(self) -> Solid:
        """The contact solid in world space."""
        return self.geometry.solid.transform(self.world_matrix[:3, :4])

    def _derived(self, solid: Solid, operation: str, suggestion: str, crease: float = 40.0) -> Mesh:
        check_solid(solid, operation, suggestion)
        out = Mesh(Geometry.from_solid(solid, crease), self.material)
        out._name, out._explicit_name = self._name, self._explicit_name
        out._sockets = {k: v.copy() for k, v in self._sockets.items()}
        out._set_world(self.world_matrix)
        out.fixed, out.allow_floating = self.fixed, self.allow_floating
        return out

    def _boolean(self, others: tuple[Mesh, ...], op: Any, verb: str, suggestion: str) -> Mesh:
        if not others:
            raise GeometryOperationError(f"{verb} needs at least one other mesh.", suggestion="Pass a mesh.")
        to_local = np.linalg.inv(self.world_matrix)
        solids = [self.geometry.solid]
        for other in others:
            if not isinstance(other, Mesh):
                raise GeometryOperationError(f"{verb} needs a Mesh, got {type(other).__name__}.",
                                             suggestion="Combine the meshes inside a Group one by one.")
            solids.append(other.geometry.solid.transform((to_local @ other.world_matrix)[:3, :4]))
        for mesh in (self, *others):
            if not mesh.geometry.watertight:
                raise GeometryOperationError(f"'{mesh.name}' is an open surface, so {verb} is undefined.",
                                             suggestion="Use a closed solid, e.g. a thin Box instead of a Plane.")
        with guard(verb, suggestion):
            result = mf.Manifold.batch_boolean(solids, op)
        return self._derived(result, verb, suggestion)

    def union(self, *others: Mesh) -> Mesh:
        """Merge with other meshes at their current world positions."""
        return self._boolean(others, mf.OpType.Add, "union", "Check that every operand is a valid solid.")

    def subtract(self, *others: Mesh) -> Mesh:
        """Cut other meshes out of this one."""
        return self._boolean(others, mf.OpType.Subtract, "subtract",
                             "The cutter removes the whole object. Make it smaller or move it.")

    def intersect(self, *others: Mesh) -> Mesh:
        """Keep only the volume shared by all meshes."""
        return self._boolean(others, mf.OpType.Intersect, "intersect",
                             "The meshes do not overlap. Move them so they share some volume.")

    def _require_closed(self, verb: str) -> None:
        if not self.geometry.watertight:
            raise GeometryOperationError(f"'{self.name}' is an open surface, so {verb} is undefined.",
                                         suggestion="Use a closed solid, e.g. a thin Box instead of a Plane.")

    def bevel(self, radius: float, segments: int = 16) -> Mesh:
        """Round convex edges and corners. Meant for low-polygon solids such as boxes and extrusions."""
        self._require_closed("bevel")
        r = m3.number(radius, "radius", above=0)
        hint = "Use a radius below half of the thinnest part."
        with guard("bevel", hint):
            ball = mf.Manifold.sphere(r, segments)
            core = self.geometry.solid.minkowski_difference(ball)
            if core.is_empty():
                raise GeometryOperationError("bevel radius is too large for this mesh.", radius=r,
                                             size=self.geometry.hull_vertices.max(0) - self.geometry.hull_vertices.min(0),
                                             suggestion=hint)
            result = core.minkowski_sum(ball)
        return self._derived(result, "bevel", hint)

    def subdivide(self, levels: int = 1, smooth: bool = False) -> Mesh:
        """Split every edge in two ``levels`` times, optionally bending faces into a smooth surface."""
        self._require_closed("subdivide")
        n = int(m3.number(levels, "levels", minimum=1, maximum=6))
        hint = "Use fewer levels."
        with guard("subdivide", hint):
            solid = self.geometry.solid
            if smooth:
                solid = mf.Manifold(solid.to_mesh64()).calculate_normals(180.0).smooth_by_normals()
            result = solid.refine(2 ** n)
        return self._derived(result, "subdivide", hint, 80.0 if smooth else 40.0)

    def mirror(self, axis: str = "x", merge: bool = False) -> Mesh:
        """Reflect through the local plane across ``axis``. ``merge`` also keeps the original half."""
        self._require_closed("mirror")
        n = _axis(axis)
        solid = self.geometry.solid.mirror(tuple(n))
        return self._derived(solid + self.geometry.solid if merge else solid, "mirror", "Use a closed solid.")

    def linear_array(self, count: int, step: VecLike) -> Mesh:
        """Merge ``count`` copies, each shifted by ``step`` metres from the one before."""
        self._require_closed("linear_array")
        n, d = _count(count), m3.vec(step, 3, "step")
        parts = [self.geometry.solid.translate(tuple(d * i)) for i in range(n)]
        return self._derived(mf.Manifold.batch_boolean(parts, mf.OpType.Add), "linear_array", "Use a closed solid.")

    def radial_array(self, count: int, radius: float = 0.0, axis: str = "y") -> Mesh:
        """Merge ``count`` copies spread evenly around ``axis``, each pushed out by ``radius``."""
        self._require_closed("radial_array")
        n, a, r = _count(count), _axis(axis), m3.number(radius, "radius", minimum=0)
        out = np.roll(a, 1)  # y -> z, x -> y, z -> x
        parts = []
        for i in range(n):
            q = m3.quat_axis_angle(a, 360 * i / n)
            parts.append(self.geometry.solid.transform(m3.compose(m3.quat_rotate(q, out * r), q, np.ones(3))[:3, :4]))
        return self._derived(mf.Manifold.batch_boolean(parts, mf.OpType.Add), "radial_array", "Use a closed solid.")


def _count(count: int) -> int:
    return int(m3.number(count, "count", minimum=1, maximum=10000))


def _axis(axis: str) -> Array:
    if axis not in ("x", "y", "z"):
        raise GeometryOperationError(f"Unknown axis '{axis}'.", suggestion="Use 'x', 'y' or 'z'.")
    out = np.zeros(3)
    out["xyz".index(axis)] = 1
    return out
