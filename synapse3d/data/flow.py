"""Pictures of data: arrows, streamlines, scatter plots, height maps and colour bars."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..core import math3d as m3
from ..core.errors import InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import AutoName, Group
from ..geometry import meshops as ops
from ..geometry.color import colorize
from ..geometry.fields import grid_faces
from ..geometry.mesh import Geometry, Mesh
from ..geometry.primitives import Text3D
from ..materials.pbr import PBRMaterial

VectorField = Callable[[Array], Array]
_PLAIN = PBRMaterial(roughness=0.6)


def _evaluate(field: VectorField, p: Array) -> Array:
    try:
        out = np.asarray(field(p), dtype=np.float64)
    except (TypeError, ValueError, IndexError) as exc:
        raise InvalidParameterError(f"The vector field failed: {exc}",
                                    suggestion="It receives an (n, 3) array and must return (n, 3) velocities.") from exc
    if out.shape != p.shape:
        raise InvalidParameterError("The vector field must return one vector per point.", expected=p.shape, got=out.shape,
                                    suggestion="Return e.g. np.column_stack([-p[:, 2], 0 * p[:, 0], p[:, 0]]).")
    return np.nan_to_num(out)


def _shape_arrays(profile: list[tuple[float, float]], sides: int) -> tuple[Array, Any]:
    """Closed body of revolution around Y from ``(radius, y)`` points that start and end on the axis."""
    a = np.arange(sides) * 2 * np.pi / sides
    v = [np.array([[0, profile[0][1], 0]])]
    v += [np.column_stack([r * np.cos(a), np.full(sides, y), r * np.sin(a)]) for r, y in profile[1:-1]]
    v.append(np.array([[0, profile[-1][1], 0]]))
    j = np.arange(sides)
    k = (j + 1) % sides
    rings = len(profile) - 2
    f = [np.column_stack([np.zeros(sides, dtype=int), 1 + j, 1 + k])]
    for i in range(rings - 1):
        lo, hi = 1 + i * sides, 1 + (i + 1) * sides
        f += [np.column_stack([lo + j, hi + j, hi + k]), np.column_stack([lo + j, hi + k, lo + k])]
    last = 1 + (rings - 1) * sides
    f.append(np.column_stack([last + j, np.full(sides, last + sides), last + k]))
    return np.vstack(v), np.vstack(f)


def arrows(points: Any, vectors: Any, size: float = 1.0, colormap: str | None = "viridis", color: Any = "#38bdf8",
           thickness: float = 0.05, name: str = AutoName("arrows")) -> Mesh:
    """One arrow per point. The longest is ``size`` metres and the others keep their proportion."""
    p, d = np.asarray(points, dtype=np.float64).reshape(-1, 3), np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
    if len(p) != len(d) or not len(p):
        raise InvalidParameterError("There must be one vector per point.", points=len(p), vectors=len(d), suggestion="Pass equal counts.")
    speed = np.linalg.norm(d, axis=1)
    top = float(speed.max()) or 1.0
    keep = speed > 1e-6 * top
    t = m3.number(thickness, "thickness", above=0)
    v, f = _shape_arrays([(0, 0), (t * .4, 0), (t * .4, .68), (t * 1.3, .68), (0, 1)], 10)
    tv, tf = ops.copies(v, f, p[keep], ops.aim(d[keep]), m3.number(size, "size", above=0) * speed[keep] / top)
    colors = None if colormap is None else np.repeat(colorize(speed[keep], colormap, (0, top)), len(v), axis=0)
    out = Mesh(Geometry.from_arrays(tv, tf, colors), _PLAIN if colors is not None else None, name)
    if colors is None:
        out.material = color
    return out.set_ghost()


def streamlines(field: VectorField, seeds: Any, length: float = 3.0, step: float = 0.03, radius: float = 0.012,
                colormap: str = "viridis", low: VecLike | None = None, high: VecLike | None = None, both: bool = True,
                name: str = AutoName("streamlines")) -> Mesh:
    """Paths of particles carried by ``field(points) -> velocities``, coloured by speed (fourth-order Runge-Kutta).

    Lines end after ``length`` metres, where the flow stops, or at the box ``low``..``high``.
    """
    start = np.asarray(seeds, dtype=np.float64).reshape(-1, 3)
    h = m3.number(step, "step", above=0)
    count = max(2, int(m3.number(length, "length", above=0) / h / (2 if both else 1)))
    lo = np.full(3, -np.inf) if low is None else m3.vec(low, 3, "low")
    hi = np.full(3, np.inf) if high is None else m3.vec(high, 3, "high")
    top = float(np.linalg.norm(_evaluate(field, start), axis=1).max()) or 1.0

    def unit(p: Array) -> Array:
        d = _evaluate(field, p)
        n = np.linalg.norm(d, axis=1, keepdims=True)
        return np.where(n > 1e-5 * top, d / np.maximum(n, 1e-300), 0)
    halves = []
    for sign in (-1, 1) if both else (1,):
        p, path, alive = start.copy(), [start.copy()], np.ones(len(start), dtype=bool)
        lengths = np.ones(len(start), dtype=int)
        for _ in range(count):
            k1 = unit(p) * sign
            k2 = unit(p + k1 * h / 2) * sign
            k3 = unit(p + k2 * h / 2) * sign
            k4 = unit(p + k3 * h) * sign
            d = (k1 + 2 * k2 + 2 * k3 + k4) / 6
            q = p + d * h
            alive &= (np.linalg.norm(d, axis=1) > 0.2) & (q >= lo).all(axis=1) & (q <= hi).all(axis=1)
            p = np.where(alive[:, None], q, p)
            lengths += alive
            path.append(p.copy())
        halves.append((np.array(path), lengths))
    lines = []
    for i in range(len(start)):
        parts = [path[:n[i], i] for path, n in halves]
        line = np.vstack([parts[0][::-1], parts[1][1:]]) if both else parts[0]
        if len(line) > 2:
            lines.append(line)
    if not lines:
        raise InvalidParameterError("The flow is zero at every seed.", suggestion="Move the seeds to where the field is not zero.")
    v, f, src, _ = ops.tubes(lines, m3.number(radius, "radius", above=0), 7)
    speed = np.linalg.norm(_evaluate(field, np.vstack(lines)), axis=1)
    return Mesh(Geometry.from_arrays(v, f, colorize(speed, colormap)[src], crease=80), _PLAIN, name).set_ghost()


def scatter(points: Any, radius: float | Any = 0.03, values: Any = None, color: Any = "#38bdf8", colormap: str = "viridis",
            name: str = AutoName("scatter")) -> Mesh:
    """Round markers. ``radius`` may differ per point; ``values`` picks the colours."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    r = np.broadcast_to(np.asarray(radius, dtype=np.float64), (len(p),)).copy()
    if not len(p) or np.any(r <= 0):
        raise InvalidParameterError("scatter needs points and positive radii.", suggestion="Pass an (n, 3) array.")
    a = np.linspace(-np.pi / 2, np.pi / 2, 9)
    v, f = _shape_arrays([(max(0.0, float(np.cos(x))), float(np.sin(x))) for x in a], 14)
    tv, tf = ops.copies(v, f, p, None, r)
    colors = None if values is None else np.repeat(colorize(np.asarray(values), colormap), len(v), axis=0)
    out = Mesh(Geometry.from_arrays(tv, tf, colors, crease=80), _PLAIN if colors is not None else None, name)
    if colors is None:
        out.material = color
    return out.set_ghost()


def height_map(heights: Any, size: tuple[float, float] = (2.0, 2.0), height: float = 0.5, colormap: str = "terrain",
               name: str = AutoName("height_map")) -> Mesh:
    """Coloured relief from a 2D array, resting on y = 0. Rows run from back to front, columns from left to right."""
    z = np.asarray(heights, dtype=np.float64)
    if z.ndim != 2 or min(z.shape) < 2 or not np.all(np.isfinite(z)):
        raise InvalidParameterError("A height map needs a finite 2D array.", shape=z.shape, suggestion="Pass heights[row, column].")
    w, d = m3.vec(size, 2, "size")
    u = (z - z.min()) / (np.ptp(z) or 1.0)
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, z.shape[1]), np.linspace(-d / 2, d / 2, z.shape[0]), indexing="ij")
    p = np.column_stack([x.ravel(), u.T.ravel() * m3.number(height, "height", above=0), y.ravel()])
    return Mesh(Geometry.from_arrays(p, grid_faces(z.shape[1], z.shape[0]), colorize(u.T.ravel(), colormap), crease=70), _PLAIN, name)


def color_bar(low: float, high: float, colormap: str = "viridis", title: str = "", height: float = 1.0, ticks: int = 5,
              color: Any = "#e5e7eb", name: str = AutoName("color_bar")) -> Group:
    """Upright legend that faces +Z: colours with numbers beside them."""
    h, n = m3.number(height, "height", above=0), 64
    w = 0.08 * h
    y = np.linspace(-h / 2, h / 2, n)
    p = np.vstack([np.column_stack([np.full(n, x), y, np.zeros(n)]) for x in (w / 2, -w / 2)])
    strip = Mesh(Geometry.from_arrays(p, grid_faces(2, n), np.tile(colorize(np.linspace(0, 1, n), colormap), (2, 1))),
                 PBRMaterial(roughness=1.0), "strip")
    out = Group(name).add(strip)
    for i, u in enumerate(np.linspace(0, 1, int(m3.number(ticks, "ticks", minimum=2, maximum=30)))):
        label = Text3D(f"{low + (high - low) * u:.4g}", 0.09 * h, 0.004 * h, None, f"tick_{i + 1}")
        label.material = color
        out.add(label.translate(w * 0.9 + label.size[0] / 2, (u - 0.5) * h))
    if title:
        t = Text3D(title, 0.1 * h, 0.004 * h, None, "title")
        t.material = color
        out.add(t.translate(t.size[0] / 2 - w / 2, h * 0.6))
    return out.set_ghost()
