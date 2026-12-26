"""Solids from 2D profiles, curves and functions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import manifold3d as mf
import numpy as np

from ..core import math3d as m3
from ..core.errors import GeometryOperationError
from ..core.math3d import Array, CatmullRom, VecLike
from ..materials.pbr import PBRMaterial
from .mesh import guard, solid_from_arrays
from .primitives import Z_TO_Y, Primitive, _segments

Profile = Sequence[Sequence[float]] | np.ndarray


def _profile(profile: Profile, label: str = "profile") -> Array:
    try:
        p = np.array(profile, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise GeometryOperationError(f"'{label}' must be a list of (x, y) points.",
                                     suggestion="Pass e.g. [(0, 0), (1, 0), (1, 1)].") from exc
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.all(np.isfinite(p)):
        raise GeometryOperationError(f"'{label}' must hold at least 3 finite (x, y) points.",
                                     suggestion="Pass e.g. [(0, 0), (1, 0), (1, 1)].")
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
    if abs(area) < 1e-14:
        raise GeometryOperationError(f"'{label}' encloses no area.",
                                     suggestion="Points must outline a region and not lie on one line.")
    return p if area > 0 else p[::-1]


def circle(radius: float, segments: int = 48) -> Array:
    """Circle profile."""
    a = np.linspace(0, 2 * np.pi, _segments(segments), endpoint=False)
    return m3.number(radius, "radius", above=0) * np.column_stack([np.cos(a), np.sin(a)])


def rectangle(width: float, height: float) -> Array:
    """Rectangle profile centred on the origin."""
    w, h = m3.number(width, "width", above=0) / 2, m3.number(height, "height", above=0) / 2
    return np.array([[-w, -h], [w, -h], [w, h], [-w, h]])


class Extrude(Primitive):
    """Push a floor-plan outline up. Profile ``(x, y)`` maps to world ``(x, -z)``: a plan seen from above.

    ``holes`` are cut out, ``bevel`` rounds the edges, ``twist`` turns the top by that many degrees.
    """

    kind = "extrude"

    def __init__(self, profile_2d: Profile, height: float = 1.0, bevel: float = 0.0,
                 material: PBRMaterial | None = None, name: str | None = None,
                 holes: Sequence[Profile] = (), twist: float = 0.0) -> None:
        h, b = m3.number(height, "height", above=0), m3.number(bevel, "bevel", minimum=0)
        outline = _profile(profile_2d)
        with guard("Extrude", "Use a simple outline that does not cross itself."):
            section = mf.CrossSection(outline)
            for hole in holes:
                section = section - mf.CrossSection(_profile(hole, "hole"))
            if b > 0:
                section = section.offset(-b, mf.JoinType.Miter)
                if section.is_empty() or h <= 2 * b:
                    raise GeometryOperationError("The bevel is too large for this extrusion.", bevel=b, height=h,
                                                 suggestion="Use a bevel below half of the thinnest part.")
            steps = max(0, int(abs(twist) / 5))
            solid = mf.Manifold.extrude(section, h - 2 * b, steps, twist).translate((0, 0, b - h / 2))
            if b > 0:
                solid = solid.minkowski_sum(mf.Manifold.sphere(b, 16))
        super().__init__(solid.transform(Z_TO_Y), material, name)


class Revolve(Primitive):
    """Spin a side outline ``(radius, y)`` around the Y axis, as on a lathe."""

    kind = "revolve"

    def __init__(self, profile_2d: Profile, angle: float = 360.0, material: PBRMaterial | None = None,
                 name: str | None = None, segments: int = 64) -> None:
        p = _profile(profile_2d)
        if p[:, 0].min() < -1e-9:
            raise GeometryOperationError("A revolve profile must not cross the axis.", min_radius=p[:, 0].min(),
                                         suggestion="Keep every x (the radius) at 0 or above.")
        a = m3.number(angle, "angle", above=0, maximum=360)
        with guard("Revolve", "Use a simple outline that does not cross itself."):
            solid = mf.Manifold.revolve(mf.CrossSection(p), _segments(segments), a)
        super().__init__(solid.transform(Z_TO_Y), material, name)


def _resample(p: Array, n: int) -> Array:
    """``n`` evenly spaced outline points, starting at the point furthest along +X."""
    i = int(np.argmax(p[:, 0] - 1e-6 * np.abs(p[:, 1])))
    ring = np.vstack([np.roll(p, -i, axis=0), p[i]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, ring[:, k]) for k in range(2)])


def _skin(rings: Array, caps: tuple[Array, Array] | None, what: str, hint: str) -> Any:
    """Close a stack of rings (``k x n x 3``) into a solid; without ``caps`` the last ring joins the first."""
    k, n = rings.shape[:2]
    faces: list[Array] = []
    j = np.arange(n)
    j2 = (j + 1) % n
    for i in range(k if caps is None else k - 1):
        a, b = i * n, ((i + 1) % k) * n
        faces += [np.column_stack([a + j, a + j2, b + j2]), np.column_stack([a + j, b + j2, b + j])]
    if caps is not None:
        for profile, base, flip in ((caps[0], 0, True), (caps[1], (k - 1) * n, False)):
            t = np.asarray(mf.triangulate([profile]))
            faces.append((t[:, ::-1] if flip else t) + base)
    return solid_from_arrays(rings.reshape(-1, 3), np.vstack(faces), what, hint)


class Loft(Primitive):
    """Blend between outlines stacked upward. ``heights`` defaults to even spacing over ``height``."""

    kind = "loft"

    def __init__(self, profiles: Sequence[Profile], height: float = 1.0, heights: Sequence[float] | None = None,
                 material: PBRMaterial | None = None, name: str | None = None, segments: int = 96) -> None:
        if len(profiles) < 2:
            raise GeometryOperationError("A loft needs at least two profiles.", suggestion="Add another profile.")
        ys = np.linspace(-0.5, 0.5, len(profiles)) * m3.number(height, "height", above=0)
        if heights is not None:
            ys = m3.vec(heights, len(profiles), "heights")
            if np.any(np.diff(ys) <= 0):
                raise GeometryOperationError("Loft heights must increase.", heights=ys,
                                             suggestion="List the profiles from bottom to top.")
        n = _segments(segments)
        flat = [_resample(_profile(p), n) for p in profiles]
        hint = "Use simple outlines that do not cross themselves."
        with guard("Loft", hint):
            rings = np.array([np.column_stack([p[:, 0], np.full(n, y), -p[:, 1]]) for p, y in zip(flat, ys, strict=True)])
            solid = _skin(rings, (flat[0], flat[-1]), "Loft", hint)
        super().__init__(solid, material, name, 30.0)


class Sweep(Primitive):
    """Pull an outline along a smooth 3D path. A ``closed`` path makes a loop."""

    kind = "sweep"

    def __init__(self, profile_2d: Profile, path_3d: Sequence[VecLike], material: PBRMaterial | None = None,
                 name: str | None = None, closed: bool = False, samples: int | None = None) -> None:
        p = _profile(profile_2d)
        curve = CatmullRom(path_3d, closed)
        k = samples or min(400, max(16, 12 * len(path_3d)))
        us = np.linspace(0, 1, k, endpoint=not closed)
        tangents = [curve.tangent(u) for u in us]
        if closed:
            tangents[0] = m3.normalize(curve.point(1e-3) - curve.point(1 - 1e-3))
        q = m3.quat_look(tangents[0])
        frames = [q]
        for a, b in zip(tangents, tangents[1:], strict=False):  # rotation-minimising frames
            q = m3.quat_mul(m3.quat_between(a, b), q)
            frames.append(q)
        if closed:  # spread the leftover twist along the loop
            end = m3.quat_mul(m3.quat_between(tangents[-1], tangents[0]), q)
            x0, x1 = m3.quat_rotate(frames[0], (1, 0, 0)), m3.quat_rotate(end, (1, 0, 0))
            twist = np.degrees(np.arctan2(np.dot(np.cross(x1, x0), tangents[0]), np.dot(x0, x1)))
            frames = [m3.quat_mul(m3.quat_axis_angle(t, twist * i / k), f)
                      for i, (t, f) in enumerate(zip(tangents, frames, strict=True))]
        hint = "Use a gentler path or a thinner profile: tight bends make the sweep cross itself."
        local = np.column_stack([p, np.zeros(len(p))])
        with guard("Sweep", hint):
            rings = np.array([local @ m3.quat_to_matrix(f).T + curve.point(u) for f, u in zip(frames, us, strict=True)])
            solid = _skin(rings, None if closed else (p, p), "Sweep", hint)
        super().__init__(solid, material, name)


class ParametricSurface(Primitive):
    """Sheet of ``thickness`` along ``f(u, v) -> (x, y, z)``."""

    kind = "surface"

    def __init__(self, f: Callable[[float, float], VecLike], u_range: Sequence[float] = (0, 1),
                 v_range: Sequence[float] = (0, 1), thickness: float = 0.01, material: PBRMaterial | None = None,
                 name: str | None = None, resolution: int = 48) -> None:
        t = m3.number(thickness, "thickness", above=0)
        n = int(m3.number(resolution, "resolution", minimum=2, maximum=512)) + 1
        u0, u1 = m3.vec(u_range, 2, "u_range")
        v0, v1 = m3.vec(v_range, 2, "v_range")
        grid = np.array([[m3.vec(f(u, v), 3, "f(u, v)") for v in np.linspace(v0, v1, n)] for u in np.linspace(u0, u1, n)])
        normal = np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1))
        length = np.linalg.norm(normal, axis=2, keepdims=True)
        if np.any(length < 1e-14):
            raise GeometryOperationError("The surface collapses to a line or point somewhere.",
                                         suggestion="Shrink the u/v range to avoid poles.")
        normal *= t / 2 / length
        verts = np.vstack([(grid + normal).reshape(-1, 3), (grid - normal).reshape(-1, 3)])
        idx = np.arange(n * n).reshape(n, n)
        a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        top = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
        rim = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
        r2 = np.roll(rim, -1)
        o = n * n
        walls = np.vstack([np.column_stack([rim, rim + o, r2 + o]), np.column_stack([rim, r2 + o, r2])])
        super().__init__(solid_from_arrays(verts, np.vstack([top, top[:, ::-1] + o, walls]), "ParametricSurface",
                                           "Use an open patch that does not cross itself."), material, name)
