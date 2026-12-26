"""Curves, axes, graphs, formulas and counters for explaining ideas."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import manifold3d as mf
import numpy as np

from ..core import math3d as m3
from ..core.errors import GeometryOperationError, InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import AutoName, Group
from ..geometry import meshops as ops
from ..geometry.color import colorize
from ..geometry.fields import grid_faces
from ..geometry.mesh import Geometry, Mesh
from ..geometry.primitives import Primitive, Text3D, _font, _outlines, default_font
from ..materials.pbr import PBRMaterial


class Curve(Mesh):
    """Round line through ``points``. ``animate.reveal`` draws it on and ``animate.morph_to`` bends it into another."""

    kind = "curve"

    def __init__(self, points: Any, radius: float = 0.01, material: PBRMaterial | str | None = None, name: str | None = None,
                 closed: bool = False) -> None:
        p = np.asarray(points, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.all(np.isfinite(p)):
            raise InvalidParameterError("A curve needs at least two finite (x, y, z) points.", shape=p.shape,
                                        suggestion="Pass an (n, 3) array.")
        self.points = np.vstack([p, p[:1]]) if closed else p
        self.radius = m3.number(radius, "radius", above=0)
        v, f, _, _ = ops.tubes([self.points], self.radius)
        super().__init__(Geometry.from_arrays(v, f, crease=80), None, name)
        if material is not None:
            self.material = material
        self.set_ghost()


class DashedLine(Mesh):
    """Dashes from ``start`` to ``end``."""

    kind = "curve"

    def __init__(self, start: VecLike, end: VecLike, dash: float = 0.05, radius: float = 0.005,
                 material: PBRMaterial | str | None = None, name: str | None = None) -> None:
        a, b = m3.vec(start, 3, "start"), m3.vec(end, 3, "end")
        n = max(1, round(float(np.linalg.norm(b - a)) / m3.number(dash, "dash", above=0) / 2))
        lines = [a + (b - a) * np.array([[i / n], [(i + 0.5) / n]]) for i in range(n)]
        v, f, _, _ = ops.tubes(lines, m3.number(radius, "radius", above=0))
        super().__init__(Geometry.from_arrays(v, f, crease=80), None, name)
        if material is not None:
            self.material = material
        self.set_ghost()


def _ticks(lo: float, hi: float, count: int = 6) -> Array:
    raw = (hi - lo) / count
    base = 10 ** np.floor(np.log10(raw))
    step = base * min((1, 2, 5, 10), key=lambda k: abs(k * base - raw))
    return np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1) * step


class Axes(Group):
    """Graph axes: ``x`` to the right, ``y`` up and, when ``z`` is given, ``z`` toward the viewer.

    Each range is ``(low, high)`` in graph units and ``size`` is the length of each axis in metres.
    :meth:`point` converts graph numbers to positions, so plots, labels and markers all line up.
    """

    kind = "axes"

    def __init__(self, x: Sequence[float] = (0, 10), y: Sequence[float] = (0, 10), z: Sequence[float] | None = None,
                 size: Sequence[float] = (3.0, 2.0, 3.0), labels: Sequence[str] = ("x", "y", "z"), color: Any = "#e5e7eb",
                 numbers: bool = True, grid: bool = True, name: str = AutoName("axes")) -> None:
        super().__init__(name)
        ranges = [x, y] if z is None else [x, y, z]
        self.low, self.high, self.length = np.zeros(3), np.ones(3), np.zeros(3)
        for k, span in enumerate(ranges):
            self.low[k], self.high[k] = m3.vec(span, 2, f"{'xyz'[k]} range")
            self.length[k] = m3.number(size[k], "size", above=0)
            if self.high[k] <= self.low[k]:
                raise InvalidParameterError(f"The {'xyz'[k]} range must go from low to high.", suggestion="e.g. x=(0, 10).")
        self.flat = z is None
        self.color = color
        unit = float(self.length.max())
        r, text = unit * 0.0035, unit * 0.045
        home = np.clip(np.zeros(3), self.low, self.high)  # axes cross at zero when it is in range
        if not self.flat:
            home = self.low.copy()
        self.home = home
        faint = PBRMaterial(base_color=color, roughness=1, opacity=0.13)
        lines = []
        for k in range(len(ranges)):
            a, b = home.copy(), home.copy()
            a[k], b[k] = self.low[k], self.high[k]
            pa, pb = self.point(*a), self.point(*b)
            shaft = Curve([pa, pb], r, color, f"axis_{'xyz'[k]}")
            tip = Curve([pb, pb + (pb - pa) / np.linalg.norm(pb - pa) * r * 7], r, color)
            ring = tip.geometry.positions.copy()
            along = (ring - pb) @ (pb - pa) / np.linalg.norm(pb - pa) / (r * 7)
            ring = pb + (ring - pb - np.outer(along * r * 7, (pb - pa) / np.linalg.norm(pb - pa))) * (3.2 * (1.001 - along))[:, None] + np.outer(along * r * 9, (pb - pa) / np.linalg.norm(pb - pa))
            tip.geometry = tip.geometry.deformed(ring)
            self.add(shaft, tip.named(f"arrow_{'xyz'[k]}"))
            if labels[k]:
                offset = np.eye(3)[k] * text * 1.6
                self.add(Text3D(labels[k], text * 1.35, r, None, f"label_{'xyz'[k]}").place_at(pb + offset).with_material(PBRMaterial.matte(color)))
            for t in _ticks(self.low[k], self.high[k]):
                at = home.copy()
                at[k] = t
                p = self.point(*at)
                if numbers and not (abs(t - home[k]) < 1e-12 and self.flat and k == 1):
                    label = Text3D(f"{t + 0.0:.6g}", text * 0.8, r, PBRMaterial.matte(color), f"number_{'xyz'[k]}_{t:.6g}")
                    w = label.size[0] / 2
                    shift = [(0, -text, 0), (-text * 0.5 - w, 0, 0), (-text * 0.5 - w, -text * 0.3, 0)][k]
                    self.add(label.place_at(p + shift))
                if grid:
                    for j in range(len(ranges)):
                        if j == k:
                            continue
                        c, d = at.copy(), at.copy()
                        c[j], d[j] = self.low[j], self.high[j]
                        lines.append(np.array([self.point(*c), self.point(*d)]))
        if lines:
            v, f, _, _ = ops.tubes(lines, r * 0.5, 5)
            self.add(Mesh(Geometry.from_arrays(v, f, crease=100), faint, "grid"))
        self.set_ghost()

    def point(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Array:
        """Position of graph coordinates in the axes' local space."""
        return self.points(np.array([[x, y, z]], dtype=np.float64))[0]

    def points(self, p: Array) -> Array:
        """:meth:`point` for many rows."""
        u = (p - self.low) / (self.high - self.low) - 0.5
        return u * self.length

    def world_point(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Array:
        """Position of graph coordinates in the world, e.g. for moving a marker."""
        return m3.transform_points(self.world_matrix, self.point(x, y, z)[None])[0]

    def _sample(self, f: Callable[[Array], Any], x: Array, what: str) -> Array:
        try:
            with np.errstate(all="ignore"):
                y = np.asarray(f(x), dtype=np.float64)
            return np.broadcast_to(y, x.shape).copy()
        except (TypeError, ValueError):
            try:
                return np.array([float(f(v)) for v in x])
            except Exception as exc:
                raise InvalidParameterError(f"The {what} function failed: {exc}", suggestion="Pass e.g. lambda x: x ** 2 or np.sin.") from exc

    def plot(self, f: Callable[[Array], Any], x: Sequence[float] | None = None, material: Any = "#fbbf24", radius: float | None = None,
             samples: int = 240, name: str = AutoName("plot")) -> Curve:
        """Graph of ``y = f(x)``, added to the axes. It is cut where it leaves the y range."""
        lo, hi = m3.vec(x, 2, "x") if x is not None else (self.low[0], self.high[0])
        xs = np.linspace(lo, hi, int(m3.number(samples, "samples", minimum=2, maximum=5000)))
        ys = self._sample(f, xs, "plot")
        ok = np.isfinite(ys) & (ys >= self.low[1] - 1e-9) & (ys <= self.high[1] + 1e-9)
        runs = np.split(np.arange(len(xs)), np.flatnonzero(np.diff(ok.astype(int))) + 1)
        inside = [r for r in runs if ok[r[0]] and len(r) > 1]
        if not inside:
            raise InvalidParameterError("The graph never enters the y range.", suggestion="Widen y=(low, high).",
                                        y_range=(self.low[1], self.high[1]))
        best = max(inside, key=len)
        p = np.column_stack([xs[best], ys[best], np.full(len(best), 0.0 if self.flat else self.low[2])])
        out = Curve(self.points(p) + (0, 0, 0.002), radius or self.length.max() * 0.006, material, name)
        self.add(out)
        return out

    def area(self, f: Callable[[Array], Any], x: Sequence[float], material: Any = "#38bdf8", opacity: float = 0.45, name: str = AutoName("area")) -> Mesh:
        """Shaded region between the graph and y = 0."""
        lo, hi = m3.vec(x, 2, "x")
        xs = np.linspace(lo, hi, 120)
        ys = np.clip(self._sample(f, xs, "area"), self.low[1], self.high[1])
        zero = np.clip(0.0, self.low[1], self.high[1])
        z = np.zeros_like(xs)
        p = np.vstack([self.points(np.column_stack([xs, ys, z])), self.points(np.column_stack([xs, z + zero, z]))])
        out = Mesh(Geometry.from_arrays(p, grid_faces(2, 120)), None, name)
        out.material = material
        out.material = out.material.with_(opacity=opacity, roughness=1.0)
        self.add(out.set_ghost())
        return out

    def surface(self, f: Callable[[Array, Array], Any], colormap: str = "viridis", resolution: int = 60, name: str = AutoName("surface")) -> Mesh:
        """Coloured graph of ``y = f(x, z)`` over the whole floor of 3D axes."""
        if self.flat:
            raise InvalidParameterError("A surface needs 3D axes.", suggestion="Create Axes(x=..., y=..., z=(-3, 3)).")
        n = int(m3.number(resolution, "resolution", minimum=2, maximum=400)) + 1
        x, z = np.meshgrid(np.linspace(self.low[0], self.high[0], n), np.linspace(self.low[2], self.high[2], n), indexing="ij")
        try:
            y = np.broadcast_to(np.asarray(f(x, z), dtype=np.float64), x.shape)
        except (TypeError, ValueError) as exc:
            raise InvalidParameterError(f"The surface function failed: {exc}", suggestion="Use numpy, e.g. lambda x, z: np.sin(x) * z.") from exc
        y = np.clip(np.nan_to_num(y, nan=self.low[1]), self.low[1], self.high[1])
        p = self.points(np.column_stack([x.ravel(), y.ravel(), z.ravel()]))
        out = Mesh(Geometry.from_arrays(p, grid_faces(n, n), colorize(y.ravel(), colormap), crease=80), PBRMaterial(roughness=0.5), name)
        self.add(out.set_ghost())
        return out

    def marker(self, x: float, y: float, z: float = 0.0, radius: float | None = None, material: Any = "#f43f5e", name: str = AutoName("marker")) -> Mesh:
        """Ball at graph coordinates."""
        from ..geometry.primitives import Sphere

        out = Sphere(radius or float(self.length.max()) * 0.018, material, name).place_at(self.point(x, y, z))
        self.add(out.set_ghost())
        return out


def bar_chart(values: Sequence[float], labels: Sequence[str] | None = None, width: float = 3.0, height: float = 1.5,
              colors: Sequence[Any] | None = None, show_values: bool = True, text_color: Any = "#e5e7eb", name: str = AutoName("bar_chart")) -> Group:
    """Upright bars standing on y = 0. Bars are named ``bar_1``, ``bar_2``... and grow with ``animate.scale_to``."""
    from ..geometry.primitives import RoundedBox

    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or not len(v) or np.any(v < 0) or not np.all(np.isfinite(v)) or v.max() == 0:
        raise InvalidParameterError("A bar chart needs values of 0 or more.", suggestion="Pass e.g. [3, 5, 2].")
    if labels is not None and len(labels) != len(v):
        raise InvalidParameterError("There must be one label per bar.", suggestion=f"Pass {len(v)} labels.")
    step = m3.number(width, "width", above=0) / len(v)
    w = step * 0.68
    out = Group(name)
    for i, value in enumerate(v):
        h = max(value / v.max() * m3.number(height, "height", above=0), 0.02 * height)
        x = (i - (len(v) - 1) / 2) * step
        r = min(0.06 * w, 0.3 * h, 0.3 * w)
        bar = RoundedBox((w, h, w), r, PBRMaterial.hue(i, max(6, len(v))), f"bar_{i + 1}", segments=12)
        if colors is not None:
            bar.material = colors[i % len(colors)]
        pivot = Group(f"pivot_{i + 1}").add(bar.translate(y=h / 2))
        pivot.position = (x, 0, 0)
        out.add(pivot)
        size = min(0.09 * height, 0.45 * w)
        if show_values:
            out.add(Text3D(f"{value:.6g}", size, 0.01 * height, PBRMaterial.matte(text_color), f"value_{i + 1}").translate(x, h + size * 0.8))
        if labels is not None:
            out.add(Text3D(labels[i], size, 0.01 * height, PBRMaterial.matte(text_color), f"label_{i + 1}").translate(x, -size * 0.8, w / 2))
    return out


class Counter(Mesh):
    """Number that changes over time: ``scene.play(counter.count_to(100, 2))``."""

    kind = "text"

    def __init__(self, value: float = 0.0, size: float = 0.3, decimals: int = 0, prefix: str = "", suffix: str = "",
                 material: PBRMaterial | str | None = None, name: str | None = None) -> None:
        self.size_of_text, self.decimals = m3.number(size, "size", above=0), int(m3.number(decimals, "decimals", minimum=0, maximum=9))
        self.prefix, self.suffix = prefix, suffix
        self._cache: dict[str, Geometry] = {}
        super().__init__(self._draw(value), None, name)
        self._base["value"] = float(value)
        if material is not None:
            self.material = material

    def text(self, value: float) -> str:
        """The number as shown."""
        return f"{self.prefix}{value:,.{self.decimals}f}{self.suffix}"

    def _draw(self, value: float) -> Geometry:
        text = self.text(value)
        if text not in self._cache:
            if len(self._cache) > 500:
                self._cache.clear()
            self._cache[text] = Text3D(text, self.size_of_text, self.size_of_text * 0.12).geometry
        return self._cache[text]

    def count_to(self, value: float, duration: float = 1.5, ease: Any = "smooth") -> Any:
        """Action: run the number up or down to ``value``."""
        from ..animation.actions import NodeAction, Sampler
        from ..animation.easing import resolve_ease

        goal, d, e = m3.number(value, "value"), m3.number(duration, "duration", above=0), resolve_ease(ease)

        def build() -> dict[str, Sampler]:
            start = self._get("value")
            return {"value": lambda tau: start + (goal - start) * e(tau / d),
                    "geometry": lambda tau: self._draw(goal if tau >= d else start + (goal - start) * e(tau / d))}
        return NodeAction(self, d, "count_to", build)


# --- formulas -----------------------------------------------------------------------------------------------

SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω", "Delta": "Δ", "Sigma": "Σ", "Omega": "Ω", "Gamma": "Γ", "Phi": "Φ",
    "eta": "η", "psi": "ψ", "chi": "χ", "kappa": "κ", "nu": "ν", "xi": "ξ", "zeta": "ζ", "Theta": "Θ", "Lambda": "Λ", "Pi": "Π", "Psi": "Ψ",
    "sum": "∑", "int": "∫", "prod": "∏", "infty": "∞", "partial": "∂", "nabla": "∇",
    "times": "×", "cdot": "·", "pm": "±", "div": "÷", "le": "≤", "ge": "≥", "ne": "≠", "approx": "≈", "to": "→", "degree": "°",
    "sin": "sin", "cos": "cos", "tan": "tan", "log": "log", "ln": "ln", "lim": "lim", "exp": "exp", "quad": "   ", ",": " "}
_TIGHT = set("+-=<>≤≥≠≈×±÷→·")

Box2 = tuple[list[Array], float, float, float]  # outlines, advance, lowest, highest


class Formula(Primitive):
    """Formula in a small LaTeX dialect: ``^``, ``_``, ``{}``, ``\\\\frac{a}{b}``, ``\\\\sqrt{x}`` and symbol names.

    ``Formula(r"x = \\\\frac{-b \\\\pm \\\\sqrt{b^2 - 4ac}}{2a}")``. ``size`` is the text height in metres.
    """

    kind = "text"

    def __init__(self, text: str, size: float = 0.3, depth: float = 0.03, material: PBRMaterial | None = None,
                 name: str | None = None) -> None:
        self.source_text = text
        contours, width, low, high = _Layout(text).run()
        if not contours:
            raise GeometryOperationError("The formula is empty.", suggestion=r"e.g. Formula(r'E = mc^2').")
        s, d = m3.number(size, "size", above=0), m3.number(depth, "depth", above=0)
        section = mf.CrossSection.non_zero(contours).scale((s, s)).translate((-width * s / 2, -(low + high) * s / 2))
        super().__init__(mf.Manifold.extrude(section, d).translate((0, 0, -d / 2)), None, name)
        if material is not None:
            self.material = material


def _rect(x0: float, y0: float, x1: float, y1: float) -> Array:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _place(box: Box2, x: float, y: float, k: float) -> list[Array]:
    return [c * k + (x, y) for c in box[0]]


class _Layout:
    """Recursive reader that returns outlines, with 1 unit = 1 em."""

    def __init__(self, text: str) -> None:
        self.text, self.i = text, 0
        self.font = str(default_font())

    def fail(self, why: str) -> GeometryOperationError:
        return GeometryOperationError(f"Cannot read the formula at position {self.i}: {why}", formula=self.text,
                                      suggestion=r"Check that every { has a }, e.g. \frac{a}{b}.")

    def run(self) -> Box2:
        out = self.row("")
        if self.i < len(self.text):
            raise self.fail("unexpected '}'")
        return out

    def glyphs(self, s: str) -> Box2:
        font = _font(self.font)
        cmap, units = font.getBestCmap(), font["head"].unitsPerEm
        missing = [c for c in s if ord(c) not in cmap]
        if missing:
            drawn = _SHAPES.get(s)
            if drawn is None:
                raise GeometryOperationError(f"The font has no symbol for {missing}.", suggestion="Use another symbol.")
            points = [np.array(p, dtype=np.float64) for p in drawn]
            both = np.vstack(points)
            return points, float(both[:, 0].max()) + 0.08, float(both[:, 1].min()), float(both[:, 1].max())
        contours = [np.asarray(c) for c in _outlines(s, self.font)] if s.strip() else []
        advance = sum(font["hmtx"][cmap[ord(c)]][0] for c in s) / units
        if not contours:
            return [], advance, 0.0, 0.5
        y = np.concatenate([c[:, 1] for c in contours])
        return contours, advance, float(y.min()), float(y.max())

    def atom(self) -> tuple[Box2, bool]:
        """One symbol or group, and whether limits go above and below it."""
        if self.i >= len(self.text):
            raise self.fail("something is missing at the end")
        c = self.text[self.i]
        self.i += 1
        if c == "{":
            out = self.row("}")
            if self.i >= len(self.text):
                raise self.fail("a { is never closed")
            self.i += 1
            return out, False
        if c != "\\":
            return self.glyphs("−" if c == "-" else c), False
        j = self.i
        while j < len(self.text) and self.text[j].isalpha():
            j += 1
        word = self.text[self.i:max(j, self.i + 1)]
        self.i = max(j, self.i + 1)
        if word == "frac":
            top, bottom = self.atom()[0], self.atom()[0]
            w = max(top[1], bottom[1]) + 0.2
            axis, k = 0.33, 0.92
            up, down = axis + 0.14 - top[2] * k, axis - 0.14 - bottom[3] * k
            parts = _place(top, (w - top[1] * k) / 2, up, k) + _place(bottom, (w - bottom[1] * k) / 2, down, k)
            return ([*parts, _rect(0.03, axis - 0.025, w - 0.03, axis + 0.025)], w, down + bottom[2] * k, up + top[3] * k), False
        if word == "sqrt":
            inner = self.atom()[0]
            lo, hi = min(inner[2], 0.0) - 0.05, max(inner[3], 0.5) + 0.14
            t, x = 0.05, 0.42
            tick = np.array([[0.0, lo + (hi - lo) * .42], [0.03, lo + (hi - lo) * .42 + .05], [0.13, lo + (hi - lo) * .5], [0.23, lo + .16], [x - .04, hi],
                             [x + inner[1] + 0.06, hi], [x + inner[1] + 0.06, hi - t], [x, hi - t], [0.25, lo], [0.21, lo], [0.09, lo + (hi - lo) * .43]])
            return ([tick[::-1], *_place(inner, x, 0, 1)], x + inner[1] + 0.1, lo, hi), False
        if word not in SYMBOLS:
            raise self.fail(f"unknown command \\{word}")
        box = self.glyphs(SYMBOLS[word]) if word not in ("sum", "prod", "int") else self.big(SYMBOLS[word])
        return box, word in ("sum", "prod", "lim")

    def big(self, s: str) -> Box2:
        c, w, lo, hi = self.glyphs(s)
        k, y = 1.35, 0.33 - 1.35 * (lo + hi) / 2
        return [p * k + (0, y) for p in c], w * k, lo * k + y, hi * k + y

    def row(self, stop: str) -> Box2:
        x, parts, low, high = 0.0, [], 0.0, 0.5
        while self.i < len(self.text) and self.text[self.i] != "}":
            if self.text[self.i] == " ":
                self.i += 1
                continue
            sign = self.text[self.i] in "+-=<>" or any(self.text.startswith("\\" + n, self.i) for n, s in SYMBOLS.items() if s in _TIGHT)
            base, stacked = self.atom()
            raised = {}
            while self.i < len(self.text) and self.text[self.i] in "^_":
                mark = self.text[self.i]
                self.i += 1
                raised[mark] = self.atom()[0]
            pad = 0.17 if sign and x > 0 else 0.0
            x += pad
            k = 0.62
            width = base[1]
            if stacked and raised:
                width = max([base[1], *(b[1] * k for b in raised.values())])
            parts += _place(base, x + (width - base[1]) / 2, 0, 1)
            low, high = min(low, base[2]), max(high, base[3])
            extra = 0.0
            for mark, b in raised.items():
                if stacked:
                    y = base[3] + 0.1 - b[2] * k if mark == "^" else base[2] - 0.1 - b[3] * k
                    parts += _place(b, x + (width - b[1] * k) / 2, y, k)
                else:
                    y = max(0.36, base[3] - 0.32) if mark == "^" else min(-0.16, base[2] - 0.02)
                    parts += _place(b, x + width + 0.03, y, k)
                    extra = max(extra, b[1] * k + 0.06)
                low, high = min(low, y + b[2] * k), max(high, y + b[3] * k)
            x += width + extra + pad
        if stop and self.i >= len(self.text):
            raise self.fail("a { is never closed")
        return parts, x, low, high


def _integral() -> list[list[tuple[float, float]]]:
    u = np.linspace(0, 1, 30)
    y = -0.2 + 1.15 * u
    x = 0.2 + 0.05 * (u - .5) * 2
    x = x + 0.13 * np.clip((u - .8) / .2, 0, 1) ** 2 - 0.13 * np.clip((.2 - u) / .2, 0, 1) ** 2
    y = y - 0.10 * np.clip((u - .9) / .1, 0, 1) ** 2 + 0.10 * np.clip((.1 - u) / .1, 0, 1) ** 2
    t = 0.018 + 0.022 * np.sin(np.pi * u)
    left, right = [(float(a - b), float(c)) for a, b, c in zip(x, t, y, strict=True)], [(float(a + b), float(c)) for a, b, c in zip(x, t, y, strict=True)]
    return [right + left[::-1]]


def _ring(cx: float, cy: float, r: float, t: float) -> list[list[tuple[float, float]]]:
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    outer = [(cx + (r + t) * float(np.cos(q)), cy + (r + t) * float(np.sin(q))) for q in a]
    inner = [(cx + (r - t) * float(np.cos(q)), cy + (r - t) * float(np.sin(q))) for q in a[::-1]]
    return [outer, inner]


# signs that the bundled font does not contain
_SHAPES: dict[str, list[list[tuple[float, float]]]] = {
    "∑": [[(0.02, -0.12), (0.6, -0.12), (0.6, -0.03), (0.17, -0.03), (0.42, 0.33), (0.17, 0.68), (0.58, 0.68), (0.58, 0.77), (0.03, 0.77),
           (0.03, 0.70), (0.3, 0.33), (0.02, -0.05)]],
    "∏": [[(0.02, 0.77), (0.02, 0.69), (0.1, 0.69), (0.1, -0.12), (0.2, -0.12), (0.2, 0.69), (0.48, 0.69), (0.48, -0.12), (0.58, -0.12),
           (0.58, 0.69), (0.66, 0.69), (0.66, 0.77)]],
    "∫": _integral(),
    "∞": _ring(0.2, 0.3, 0.13, 0.03) + _ring(0.46, 0.3, 0.13, 0.03),
    "∇": [[(0.02, 0.7), (0.3, 0.0), (0.36, 0.0), (0.64, 0.7)], [(0.13, 0.62), (0.53, 0.62), (0.33, 0.12)]],
    "→": [[(0.03, 0.29), (0.5, 0.29), (0.5, 0.2), (0.7, 0.32), (0.5, 0.44), (0.5, 0.35), (0.03, 0.35)]],
    "≤": [[(0.5, 0.62), (0.5, 0.54), (0.15, 0.38), (0.5, 0.22), (0.5, 0.14), (0.05, 0.35), (0.05, 0.41)], [(0.05, 0.02), (0.5, 0.02), (0.5, 0.09), (0.05, 0.09)]],
    "≥": [[(0.05, 0.14), (0.05, 0.22), (0.4, 0.38), (0.05, 0.54), (0.05, 0.62), (0.5, 0.41), (0.5, 0.35)], [(0.05, 0.02), (0.5, 0.02), (0.5, 0.09), (0.05, 0.09)]],
    "≠": [[(0.05, 0.20), (0.5, 0.20), (0.5, 0.27), (0.05, 0.27)], [(0.05, 0.38), (0.5, 0.38), (0.5, 0.45), (0.05, 0.45)],
          [(0.14, 0.06), (0.2, 0.06), (0.41, 0.59), (0.35, 0.59)]],
    "∂": [*_ring(0.27, 0.2, 0.18, 0.035), [(0.41, 0.2), (0.485, 0.2), (0.48, 0.45), (0.42, 0.62), (0.3, 0.72), (0.16, 0.72), (0.1, 0.66),
                                          (0.14, 0.61), (0.28, 0.65), (0.37, 0.55), (0.405, 0.42)]],
    "≈": [[(0.05 + 0.5 * i / 20, 0.24 + dy + 0.045 * float(np.sin(2 * np.pi * i / 20))) for i in range(21)]
          + [(0.05 + 0.5 * i / 20, 0.30 + dy + 0.045 * float(np.sin(2 * np.pi * i / 20))) for i in range(20, -1, -1)] for dy in (0, 0.16)],
}
