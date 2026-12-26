"""Point clouds: clean, segment, align and turn scans into solid meshes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

from ..core import math3d as m3
from ..core.errors import GeometryOperationError, InvalidParameterError
from ..core.math3d import Array
from ..core.node import AutoName
from ..geometry import meshops as ops
from ..geometry.color import colorize
from ..geometry.fields import Volume
from ..geometry.mesh import Geometry, Mesh
from ..materials.pbr import PBRMaterial

Mask = NDArray[Any]


class Alignment(NamedTuple):
    """Result of :meth:`PointCloud.align_to`: a 4x4 ``matrix``, the share of matched points and their RMS distance."""

    matrix: Array
    overlap: float
    rms: float


class PlaneFit(NamedTuple):
    """Plane ``normal . p = offset`` and a mask of the points on it."""

    normal: Array
    offset: float
    inliers: Mask


class PointCloud:
    """Points in world space with optional normals and sRGB colours. Methods return new clouds."""

    def __init__(self, points: Any, normals: Any = None, colors: Any = None) -> None:
        self.points = np.array(points, dtype=np.float64).reshape(-1, 3)
        if not len(self.points) or not np.all(np.isfinite(self.points)):
            raise InvalidParameterError("A point cloud needs at least one finite point.", suggestion="Remove NaN rows first.")
        self.normals = None if normals is None else np.array(normals, dtype=np.float64).reshape(-1, 3)
        self.colors = None if colors is None else np.array(colors, dtype=np.float64).reshape(-1, 3)
        for label, a in (("normals", self.normals), ("colors", self.colors)):
            if a is not None and len(a) != len(self.points):
                raise InvalidParameterError(f"There must be one row of {label} per point.", points=len(self.points), rows=len(a),
                                            suggestion=f"Leave {label} out or give one per point.")

    def __len__(self) -> int:
        return len(self.points)

    # --- files -------------------------------------------------------------------------------------------

    @classmethod
    def from_mesh(cls, mesh: Mesh, count: int = 5000, noise: float = 0.0, seed: int = 0) -> PointCloud:
        """Scan a mesh: random surface points, optionally blurred by ``noise`` metres."""
        p, n = mesh.sample_points(count, seed)
        return cls(p + np.random.default_rng(seed + 1).normal(scale=noise, size=p.shape) if noise > 0 else p, n)

    @classmethod
    def from_depth(cls, depth: Any, fov: float = 60.0, colors: Any = None) -> PointCloud:
        """Points from a depth image (metres along the view axis; 0 or NaN is no reading), seen from the origin along -Z."""
        d = np.asarray(depth, dtype=np.float64)
        if d.ndim != 2:
            raise InvalidParameterError("A depth image must be 2D.", shape=d.shape, suggestion="Pass depth[row, column].")
        h, w = d.shape
        f = h / 2 / np.tan(np.radians(m3.number(fov, "fov", above=0, maximum=170)) / 2)
        y, x = np.mgrid[0:h, 0:w] + 0.5
        ok = np.isfinite(d) & (d > 0)
        p = np.stack([(x - w / 2) / f * d, (h / 2 - y) / f * d, -d], axis=-1)[ok]
        return cls(p, colors=None if colors is None else np.asarray(colors, dtype=np.float64)[ok])

    @classmethod
    def load(cls, path: str | Path) -> PointCloud:
        """Read ``.npy``, or text (``.xyz``, ``.txt``, ``.csv``) with x y z and optional extra columns
        nx ny nz (6 columns) or nx ny nz r g b (9 columns)."""
        p = Path(path)
        try:
            if p.suffix.lower() == ".npy":
                a = np.load(p, allow_pickle=False)
            else:
                rows = p.read_text(encoding="utf8").replace(",", " ").splitlines()
                a = np.array([[float(x) for x in r.split()] for r in rows if r.strip() and not r.lstrip().startswith("#")])
        except (OSError, ValueError) as exc:
            raise GeometryOperationError(f"Cannot read '{path}': {exc}", suggestion="Use .npy or rows of x y z numbers.") from exc
        if a.ndim != 2 or a.shape[1] not in (3, 6, 9):
            raise GeometryOperationError("The file must have 3, 6 or 9 columns.", shape=a.shape,
                                         suggestion="x y z, then optionally nx ny nz, then r g b (0..1).")
        return cls(a[:, :3], a[:, 3:6] if a.shape[1] > 3 else None, a[:, 6:9] if a.shape[1] > 6 else None)

    def save(self, path: str | Path) -> Path:
        """Write ``.npy`` or text in the layout that :meth:`load` reads. Colours are kept only with normals."""
        p = Path(path)
        a = np.column_stack([x for x in (self.points, self.normals, self.colors if self.normals is not None else None) if x is not None])
        if p.suffix.lower() == ".npy":
            np.save(p, a)
        else:
            np.savetxt(p, a, fmt="%.7g")
        return p

    # --- cleaning ----------------------------------------------------------------------------------------

    def select(self, mask: Any) -> PointCloud:
        """Keep the points marked by a boolean mask or index list."""
        return PointCloud(self.points[mask], None if self.normals is None else self.normals[mask],
                          None if self.colors is None else self.colors[mask])

    def transform(self, matrix: Array) -> PointCloud:
        """Apply a 4x4 matrix of rotation and shift."""
        m = np.asarray(matrix, dtype=np.float64)
        return PointCloud(m3.transform_points(m, self.points), None if self.normals is None else self.normals @ m[:3, :3].T, self.colors)

    def downsample(self, cell: float) -> PointCloud:
        """Average all points in each cube of ``cell`` metres."""
        key = np.floor(self.points / m3.number(cell, "cell", above=0)).astype(np.int64)
        index, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)[1:]
        index = index.reshape(-1)

        def mean(a: Array | None) -> Array | None:
            return None if a is None else np.column_stack([np.bincount(index, a[:, k]) / count for k in range(3)])
        n = mean(self.normals)
        points = mean(self.points)
        return PointCloud(points, None if n is None else n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None], mean(self.colors))

    def remove_outliers(self, neighbors: int = 16, spread: float = 2.0) -> PointCloud:
        """Drop points whose neighbours are unusually far away (more than ``spread`` standard deviations)."""
        k = min(len(self), int(m3.number(neighbors, "neighbors", minimum=2)) + 1)
        d = cKDTree(self.points).query(self.points, k=k)[0][:, 1:].mean(axis=1)
        return self.select(d <= d.mean() + m3.number(spread, "spread", above=0) * d.std())

    def estimate_normals(self, neighbors: int = 12) -> PointCloud:
        """Fit a small plane around every point and make neighbouring normals agree, facing outward."""
        k = min(len(self), int(m3.number(neighbors, "neighbors", minimum=3)))
        dist, near = cKDTree(self.points).query(self.points, k=k)
        q = self.points[near] - self.points[near].mean(axis=1, keepdims=True)
        n = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))[1][:, :, 0]
        i, j = np.repeat(np.arange(len(n)), k - 1), near[:, 1:].ravel()
        step = self.points[j] - self.points[i]
        step /= np.maximum(np.linalg.norm(step, axis=1), 1e-12)[:, None]
        # walk along the surface: a step in the direction of the normal leads to the other side of a thin wall
        cost = 1.0001 - np.abs(np.einsum("ij,ij->i", n[i], n[j])) + 2 * np.abs(np.einsum("ij,ij->i", step, n[i])) ** 2
        graph = sp.coo_matrix((cost, (i, j)), shape=(len(n),) * 2).tocsr()
        tree = minimum_spanning_tree(graph.maximum(graph.T))
        groups, label = connected_components(tree, directed=False)
        for group in range(groups):
            members = np.flatnonzero(label == group)
            center = self.points[members].mean(axis=0)
            top = members[np.argmax(np.linalg.norm(self.points[members] - center, axis=1))]
            if n[top] @ (self.points[top] - center) < 0:
                n[top] *= -1
            order, parent = breadth_first_order(tree, top, directed=False)
            for x in order[1:]:
                if n[x] @ n[parent[x]] < 0:
                    n[x] *= -1
        return PointCloud(self.points, n, self.colors)

    # --- finding structure -------------------------------------------------------------------------------

    def find_plane(self, tolerance: float = 0.01, tries: int = 400, seed: int = 0) -> PlaneFit:
        """Largest flat area, such as the floor (RANSAC)."""
        if len(self) < 3:
            raise InvalidParameterError("A plane needs at least 3 points.", suggestion="Pass a larger cloud.")
        rng = np.random.default_rng(seed)
        tol = m3.number(tolerance, "tolerance", above=0)
        t = self.points[rng.integers(0, len(self), (int(m3.number(tries, "tries", minimum=1)), 3))]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        length = np.linalg.norm(n, axis=1)
        n = n[length > 1e-12] / length[length > 1e-12, None]
        off = np.einsum("ij,ij->i", n, t[length > 1e-12, 0])
        test = self.points[rng.choice(len(self), min(len(self), 4000), replace=False)]
        best = int((np.abs(test @ n.T - off) < tol).sum(axis=0).argmax())
        normal, offset = n[best], off[best]
        for _ in range(3):
            on = np.abs(self.points @ normal - offset) < tol
            c = self.points[on].mean(axis=0)
            normal = np.linalg.svd(self.points[on] - c, full_matrices=False)[2][2]
            offset = float(normal @ c)
        if normal[np.argmax(np.abs(normal))] < 0:
            normal, offset = -normal, -offset
        return PlaneFit(normal, offset, np.abs(self.points @ normal - offset) < tol)

    def cluster(self, distance: float, minimum: int = 10) -> NDArray[np.int64]:
        """Label groups of points that are within ``distance`` of each other (DBSCAN). -1 is noise; 0 is the largest."""
        r = m3.number(distance, "distance", above=0)
        pairs = cKDTree(self.points).query_pairs(r, output_type="ndarray")
        n = len(self)
        core = np.bincount(pairs.ravel(), minlength=n) + 1 >= int(m3.number(minimum, "minimum", minimum=1))
        both = pairs[core[pairs].all(axis=1)]
        label = connected_components(sp.coo_matrix((np.ones(len(both)), (both[:, 0], both[:, 1])), shape=(n, n)), directed=False)[1]
        label = np.where(core, label, -1)
        for a, b in (pairs.T, pairs[:, ::-1].T):  # border points join a neighbouring group
            edge = core[a] & ~core[b]
            label[b[edge]] = label[a[edge]]
        found, count = np.unique(label[label >= 0], return_counts=True)
        rename = np.full(n + 1, -1)
        rename[found[np.argsort(-count, kind="stable")]] = np.arange(len(found))
        return rename[label]

    def align_to(self, target: PointCloud, distance: float | None = None, search: bool = True, iterations: int = 60) -> Alignment:
        """Rotation and shift that lay this cloud onto ``target`` (point-to-plane ICP).

        ``search`` first tries many starting rotations, so the clouds may begin in any pose. ``distance`` is how far
        apart matching points may be at the end; the default follows the density of the target.
        """
        goal = target if target.normals is not None else target.estimate_normals()
        tree = cKDTree(goal.points)
        gap = float(np.median(tree.query(goal.points, k=2)[0][:, 1]))
        limit = 3 * gap if distance is None else m3.number(distance, "distance", above=0)
        size = float(np.linalg.norm(np.ptp(goal.points, axis=0)))
        rng = np.random.default_rng(0)
        few = self.points[rng.choice(len(self), min(len(self), 400), replace=False)]
        some = self.points[rng.choice(len(self), min(len(self), 4000), replace=False)]
        starts = [np.eye(4)]
        if search:
            shift = goal.points.mean(axis=0)
            axes = [np.eye(3), *(m3.quat_to_matrix(m3.normalize(q)) for q in rng.normal(size=(59, 4)))]
            starts += [_rigid(r, shift - r @ self.points.mean(axis=0)) for r in axes]
        results = [_icp(few, goal, tree, m, 25, size * 0.3, 2 * limit) for m in starts]
        results.sort(key=lambda m: float(np.minimum(tree.query(m3.transform_points(m, few))[0], 4 * limit).mean()))
        finals = [_icp(some, goal, tree, m, int(iterations), 6 * limit, limit) for m in results[:3]]

        def error(m: Array) -> float:
            return float(np.minimum(tree.query(m3.transform_points(m, some))[0], 2 * limit).mean())
        best = min(finals, key=error)
        d = tree.query(m3.transform_points(best, self.points))[0]
        ok = d < limit
        return Alignment(best, float(ok.mean()), float(np.sqrt((d[ok] ** 2).mean())) if ok.any() else float("inf"))

    # --- making things to look at ------------------------------------------------------------------------

    def color_by(self, values: Any = "y", colormap: str = "viridis") -> PointCloud:
        """Colour by ``"x"``/``"y"``/``"z"`` or by one number per point (labels work too)."""
        if isinstance(values, str):
            if values not in ("x", "y", "z"):
                raise InvalidParameterError(f"Unknown values '{values}'.", suggestion="Use 'x', 'y', 'z' or an array.")
            values = self.points[:, "xyz".index(values)]
        return PointCloud(self.points, self.normals, colorize(np.asarray(values), colormap))

    def to_mesh(self, radius: float | None = None, material: PBRMaterial | str | None = None, name: str = AutoName("points")) -> Mesh:
        """Draw every point as a small eight-sided bead."""
        if radius is None:
            radius = 0.4 * float(np.median(cKDTree(self.points).query(self.points, k=min(2, len(self)))[0][..., -1])) or 0.01
        v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
        f = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
        p, faces = ops.copies(v * m3.number(radius, "radius", above=0), f, self.points)
        out = Mesh(Geometry.from_arrays(p, faces, None if self.colors is None else np.repeat(self.colors, 6, axis=0), crease=100), None, name)
        if material is not None:
            out.material = material
        return out.set_ghost()

    def reconstruct(self, resolution: int = 64, material: PBRMaterial | str | None = None, name: str = AutoName("scan")) -> Mesh:
        """Closed surface through the points. Small gaps are bridged; normals are estimated when missing."""
        cloud = self if self.normals is not None else self.estimate_normals()
        assert cloud.normals is not None
        lo, hi = cloud.points.min(axis=0), cloud.points.max(axis=0)
        step = float((hi - lo).max()) / int(m3.number(resolution, "resolution", minimum=8, maximum=256))
        tree = cKDTree(cloud.points)
        width = max(1.5 * step, 1.5 * float(np.median(tree.query(cloud.points, k=min(7, len(self)))[0][:, -1])))
        k = min(12, len(self))

        def signed(p: Array) -> Array:
            d, i = tree.query(p, k=k)
            w = np.exp(-(d ** 2 - d[:, :1] ** 2) / width ** 2)
            offset = np.einsum("nkj,nkj->nk", p[:, None] - cloud.points[i], cloud.normals[i])  # type: ignore[index]
            return (w * offset).sum(axis=1) / w.sum(axis=1)
        volume = Volume.from_function(signed, lo - 3 * step, hi + 3 * step, resolution + 6)
        parts = volume.isosurface(0.0, material, name).split_parts()
        out = max(parts, key=lambda m: float(np.prod(m.size)))
        out.name = name
        return out


def _rigid(r: Array, t: Array) -> Array:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


def _icp(p: Array, goal: PointCloud, tree: Any, m: Array, rounds: int, reach: float, limit: float) -> Array:
    """Point-to-plane steps with a matching distance that shrinks from ``reach`` to ``limit``."""
    assert goal.normals is not None
    shrink = (limit / reach) ** (1 / max(1, rounds * 0.7)) if reach > limit else 1.0
    for _ in range(rounds):
        q = m3.transform_points(m, p)
        d, i = tree.query(q)
        ok = d < reach
        reach = max(limit, reach * shrink)
        if ok.sum() < 6:
            continue
        q, g, n = q[ok], goal.points[i[ok]], goal.normals[i[ok]]
        c = q.mean(axis=0)
        w = 1 / (1 + (d[ok] / limit) ** 2)
        a = np.column_stack([np.cross(q - c, n), n])
        b = np.einsum("ij,ij->i", g - q, n)
        x = np.linalg.lstsq((a * w[:, None]).T @ a + 1e-9 * len(a) * np.eye(6), (a * w[:, None]).T @ b, rcond=None)[0]
        angle = float(np.linalg.norm(x[:3]))
        r = m3.quat_to_matrix(m3.quat_axis_angle(x[:3], np.degrees(angle))) if angle > 1e-12 else np.eye(3)
        m = _rigid(r, c + x[3:] - r @ c) @ m
        if angle < 1e-8 and np.linalg.norm(x[3:]) < 1e-9 and reach <= limit:
            break
    return m
