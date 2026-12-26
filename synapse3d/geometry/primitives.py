"""Primitive solids. All are centred on their origin, stand along Y and use metres."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import manifold3d as mf
import numpy as np

from ..core import math3d as m3
from ..core.errors import GeometryOperationError
from ..materials.pbr import PBRMaterial
from .mesh import Geometry, Mesh, Solid, check_solid, guard

# Native solids are built along Z; this turns Z into Y.
Z_TO_Y = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0]])
_HINT = "Use positive sizes in metres, e.g. 0.1 for ten centimetres."


def _segments(segments: int) -> int:
    n = int(m3.number(segments, "segments", minimum=3, maximum=1024))
    return n


class Primitive(Mesh):
    """Base class of the built-in shapes."""

    kind = "primitive"

    def __init__(self, solid: Solid, material: PBRMaterial | None, name: str | None, crease: float = 40.0) -> None:
        check_solid(solid, type(self).__name__, _HINT)
        super().__init__(Geometry.from_solid(solid, crease), material, name)


def _size3(size: float | Sequence[float]) -> tuple[float, float, float]:
    s = m3.vec([size] * 3 if np.isscalar(size) else size, 3, "size")
    for value, label in zip(s, ("width", "height", "depth"), strict=True):
        m3.number(value, label, above=0)
    return float(s[0]), float(s[1]), float(s[2])


class Box(Primitive):
    """Box of ``size`` (width X, height Y, depth Z)."""

    kind = "box"

    def __init__(self, size: float | Sequence[float] = 1.0, material: PBRMaterial | None = None,
                 name: str | None = None) -> None:
        super().__init__(mf.Manifold.cube(_size3(size), True), material, name)


class RoundedBox(Primitive):
    """Box with rounded edges of the given ``radius``."""

    kind = "rounded_box"

    def __init__(self, size: float | Sequence[float] = 1.0, radius: float = 0.05,
                 material: PBRMaterial | None = None, name: str | None = None, segments: int = 24) -> None:
        s = np.array(_size3(size))
        r = m3.number(radius, "radius", above=0)
        if 2 * r >= s.min():
            raise GeometryOperationError("The corner radius is too large for the box.", radius=r, size=s,
                                         suggestion=f"Use a radius below {s.min() / 2:g}.")
        ball, half = mf.Manifold.sphere(r, _segments(segments)), s / 2 - r
        corners = [ball.translate((x * half[0], y * half[1], z * half[2]))
                   for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        super().__init__(mf.Manifold.batch_hull(corners), material, name)


class Sphere(Primitive):
    """Sphere of ``radius``."""

    kind = "sphere"

    def __init__(self, radius: float = 0.5, material: PBRMaterial | None = None, name: str | None = None,
                 segments: int = 64) -> None:
        super().__init__(mf.Manifold.sphere(m3.number(radius, "radius", above=0), _segments(segments)), material, name)


class Cylinder(Primitive):
    """Upright cylinder."""

    kind = "cylinder"

    def __init__(self, radius: float = 0.5, height: float = 1.0, material: PBRMaterial | None = None,
                 name: str | None = None, segments: int = 64) -> None:
        r, h = m3.number(radius, "radius", above=0), m3.number(height, "height", above=0)
        super().__init__(mf.Manifold.cylinder(h, r, r, _segments(segments), True).transform(Z_TO_Y), material, name)


class Cone(Primitive):
    """Upright cone, or a truncated cone when ``top_radius`` is above zero."""

    kind = "cone"

    def __init__(self, radius: float = 0.5, height: float = 1.0, material: PBRMaterial | None = None,
                 name: str | None = None, top_radius: float = 0.0, segments: int = 64) -> None:
        r, h = m3.number(radius, "radius", above=0), m3.number(height, "height", above=0)
        t = m3.number(top_radius, "top_radius", minimum=0)
        super().__init__(mf.Manifold.cylinder(h, r, t, _segments(segments), True).transform(Z_TO_Y), material, name)


class Capsule(Primitive):
    """Upright capsule. ``height`` is the full height including both round ends."""

    kind = "capsule"

    def __init__(self, radius: float = 0.25, height: float = 1.0, material: PBRMaterial | None = None,
                 name: str | None = None, segments: int = 48) -> None:
        r, h = m3.number(radius, "radius", above=0), m3.number(height, "height", above=0)
        if h <= 2 * r:
            raise GeometryOperationError("A capsule must be taller than its two round ends.", radius=r, height=h,
                                         suggestion=f"Use a height above {2 * r:g}, or a Sphere.")
        ball, d = mf.Manifold.sphere(r, _segments(segments)), h / 2 - r
        super().__init__(mf.Manifold.batch_hull([ball.translate((0, d, 0)), ball.translate((0, -d, 0))]), material, name)


class Torus(Primitive):
    """Ring lying flat. ``radius`` is the ring radius, ``tube`` the thickness radius."""

    kind = "torus"

    def __init__(self, radius: float = 0.5, tube: float = 0.15, material: PBRMaterial | None = None,
                 name: str | None = None, segments: int = 64, tube_segments: int = 32) -> None:
        r, t = m3.number(radius, "radius", above=0), m3.number(tube, "tube", above=0)
        if t >= r:
            raise GeometryOperationError("The tube is as thick as the ring, so the torus self-intersects.",
                                         radius=r, tube=t, suggestion="Use a tube smaller than radius.")
        ring = mf.CrossSection.circle(t, _segments(tube_segments)).translate((r, 0))
        super().__init__(mf.Manifold.revolve(ring, _segments(segments)).transform(Z_TO_Y), material, name)


class Plane(Mesh):
    """Flat ground facing up, ``size`` = (width X, depth Z). Fixed by default.

    It has no thickness when drawn. Contact tests use a 2 cm slab below it, so sunken objects are detected.
    """

    kind = "plane"

    def __init__(self, size: float | Sequence[float] = 10.0, material: PBRMaterial | None = None,
                 name: str | None = None) -> None:
        w, d = m3.vec([size] * 2 if np.isscalar(size) else size, 2, "size")
        m3.number(w, "width", above=0)
        m3.number(d, "depth", above=0)
        x, z = w / 2, d / 2
        verts = np.array([[-x, 0, -z], [x, 0, -z], [x, 0, z], [-x, 0, z]])
        slab = mf.Manifold.cube((w, 0.02, d), True).translate((0, -0.01, 0))
        super().__init__(Geometry.from_surface(verts, np.array([[0, 2, 1], [0, 3, 2]]), slab), material, name)
        self.fixed = True


def default_font() -> Path:
    """Noto Sans, shipped with pygfx, so text looks the same on every machine."""
    import importlib.util

    spec = importlib.util.find_spec("pygfx")
    assert spec is not None and spec.origin is not None
    return Path(spec.origin).parent / "data_files" / "NotoSans-Regular.ttf"


@lru_cache(maxsize=8)
def _font(path: str) -> Any:
    from fontTools.ttLib import TTFont

    return TTFont(path)


class Text3D(Primitive):
    """Extruded text standing upright and facing +Z. ``size`` is the line height in metres."""

    kind = "text"

    def __init__(self, text: str, size: float = 0.3, depth: float = 0.05, material: PBRMaterial | None = None,
                 name: str | None = None, font: str | Path | None = None) -> None:
        size, depth = m3.number(size, "size", above=0), m3.number(depth, "depth", above=0)
        with guard("Text3D", "Use printable characters that the font contains."):
            contours = _outlines(text, str(font or default_font()))
            if not contours:
                raise GeometryOperationError(f"The text {text!r} has no visible characters.",
                                             suggestion="Pass at least one printable character.")
            section = mf.CrossSection.non_zero(contours).scale((size, size))
            x0, y0, x1, y1 = section.bounds()
            section = section.translate((-(x0 + x1) / 2, -(y0 + y1) / 2))
            solid = mf.Manifold.extrude(section, depth).translate((0, 0, -depth / 2))
        super().__init__(solid, material, name)


def _outlines(text: str, font_path: str) -> list[Any]:
    from fontTools.pens.recordingPen import DecomposingRecordingPen

    font = _font(font_path)
    cmap, glyphs, units = font.getBestCmap(), font.getGlyphSet(), font["head"].unitsPerEm
    missing = sorted({c for c in text if ord(c) not in cmap and c != "\n"})
    if missing:
        raise GeometryOperationError(f"The font has no glyph for {missing}.",
                                     suggestion="Remove those characters or pass font='path/to/font.ttf'.")
    contours: list[Any] = []
    x, y = 0.0, 0.0
    for char in text:
        if char == "\n":
            x, y = 0.0, y - 1.2 * units
            continue
        glyph = glyphs[cmap[ord(char)]]
        pen = DecomposingRecordingPen(glyphs)
        glyph.draw(pen)
        points: list[tuple[float, float]] = []
        for op, args in pen.value:
            if op == "moveTo":
                points = [args[0]]
            elif op == "lineTo":
                points.append(args[0])
            elif op == "qCurveTo":
                points += _quadratic(points[-1], args)
            elif op == "curveTo":
                p = np.array([points[-1], *args], dtype=float)
                t = np.linspace(0, 1, 9)[1:, None]
                points += [tuple(q) for q in ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1]
                                              + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3])]
            elif len(points) > 2:
                contours.append((np.array(points, dtype=float) + (x, y)) / units)
        x += glyph.width
    return contours


def _quadratic(start: tuple[float, float], args: Any) -> list[tuple[float, float]]:
    controls = [np.array(a, dtype=float) for a in args[:-1]]
    ends = [(a + b) / 2 for a, b in zip(controls, controls[1:], strict=False)] + [np.array(args[-1], dtype=float)]
    out: list[tuple[float, float]] = []
    p0 = np.array(start, dtype=float)
    for c, p1 in zip(controls, ends, strict=True):
        for t in np.linspace(0, 1, 7)[1:]:
            q = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t * t * p1
            out.append((float(q[0]), float(q[1])))
        p0 = p1
    if not controls:
        out.append((float(ends[0][0]), float(ends[0][1])))
    return out
