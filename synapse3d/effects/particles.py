"""Particles whose position is a formula of time, so any frame can be drawn on its own."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np

from ..core import math3d as m3
from ..core.errors import InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import AutoName, Group, SceneNode
from ..geometry import meshops as ops
from ..geometry.bvh import build, ray_cast
from ..geometry.color import colorize
from ..geometry.mesh import Geometry, Mesh
from ..geometry.primitives import Box, Sphere
from ..geometry.tools import drape
from ..materials.pbr import PBRMaterial, parse_color


class State(NamedTuple):
    """All particles at one moment. ``size`` 0 hides a particle; ``turn`` holds 3x3 rotations."""

    position: Array
    size: Array
    turn: Array | None = None
    color: Array | None = None


class Particles(Mesh):
    """Many copies of ``shape`` in one mesh. ``motion(t) -> State`` places all ``count`` of them.

    ``motion`` must depend only on ``t``.
    """

    kind = "particles"

    def __init__(self, shape: Mesh, count: int, motion: Callable[[float], State], material: PBRMaterial | str | None = None,
                 name: str | None = None) -> None:
        n = int(m3.number(count, "count", minimum=1, maximum=200_000))
        v, f = shape.geometry.welded
        first = motion(0.0)
        if np.shape(first.position) != (n, 3) or np.shape(first.size)[0] != n:
            raise InvalidParameterError("The motion must return one position and size per particle.", count=n,
                                        got=np.shape(first.position), suggestion="Return State(positions (n, 3), sizes (n,)).")
        p, faces = ops.copies(v, f, np.zeros((n, 3)))
        colors = None if first.color is None else np.repeat(first.color, len(v), axis=0)
        super().__init__(Geometry.from_arrays(p, faces, colors, crease=60), None, name)
        self.material = material if material is not None else shape.material
        self._rest, self._local, self.motion = self.geometry, v[self.geometry.source % len(v)], motion
        self._owner = self.geometry.source // len(v)
        self.set_ghost()
        self.cast_shadow = False
        self.add_updater(lambda _, t: self._place(t))
        self._place(0.0)

    def _place(self, t: float) -> None:
        s = self.motion(t)
        size = np.asarray(s.size, dtype=np.float64)
        q = self._local * (size[self._owner, None] if size.ndim == 1 else size[self._owner])
        if s.turn is not None:
            q = np.einsum("nij,nj->ni", s.turn[self._owner], q)
        self.geometry = self._rest.deformed(q + s.position[self._owner], None if s.color is None else s.color[self._owner])


def _hash(*keys: Any) -> Array:
    """Repeatable random numbers in 0..1 for matching integer arrays."""
    h: Any = np.uint64(1469598103)
    for k in keys:
        h = (h ^ np.asarray(k).astype(np.int64).astype(np.uint64)) * np.uint64(0x9E3779B97F4A7C15)
        h = h ^ (h >> np.uint64(29))
    h = h * np.uint64(0xBF58476D1CE4E5B9)
    return np.asarray((h ^ (h >> np.uint64(32))) & np.uint64(0xFFFFFFFF), dtype=np.float64) / 2 ** 32


def _life(t: float, n: int, seconds: float) -> tuple[Array, Array]:
    """Age 0..1 and life number of ``n`` particles that are born one after another, forever."""
    x = t / seconds + np.arange(n) / n + 1.0
    return x % 1, np.floor(x)


def _ceiling(points: Array, shelters: Sequence[SceneNode], ground: float) -> Array:
    """Height at which something falling straight down onto each (x, z) lands."""
    top = np.full(len(points), ground)
    if shelters:
        pieces = [drape(s) for s in shelters]
        tri = np.concatenate([v[f] for v, f in pieces])
        high = float(tri[..., 1].max()) + 1
        o = np.column_stack([points[:, 0], np.full(len(points), high), points[:, 1]])
        d, hit = ray_cast(tri, o, np.repeat([[0.0, -1.0, 0.0]], len(o), axis=0), build(tri))
        top = np.where(hit >= 0, np.maximum(high - np.where(hit >= 0, d, 0), ground), ground)
    return top


def _area(area: Any) -> tuple[float, float]:
    w, d = m3.vec([area] * 2 if np.isscalar(area) else area, 2, "area")
    if min(w, d) <= 0:
        raise InvalidParameterError("The area must be positive.", suggestion="Use metres, e.g. (8, 6).")
    return float(w), float(d)


def rain(area: float | Sequence[float] = 8.0, count: int = 400, height: float = 6.0, speed: float = 9.0, center: VecLike = (0, 0, 0),
         shelters: Sequence[SceneNode] = (), length: float = 0.35, color: Any = "#cfe6ff", splashes: bool = True, name: str = AutoName("rain")) -> Group:
    """Falling drops with splash rings. Drops stop on the ``shelters`` (umbrellas, roofs) at their place right now."""
    w, d = _area(area)
    c, n = m3.vec(center, 3, "center"), int(m3.number(count, "count", minimum=1))
    h, v = m3.number(height, "height", above=0), m3.number(speed, "speed", above=0)
    i = np.arange(n)
    xz = np.column_stack([(_hash(i, 1) - .5) * w, (_hash(i, 2) - .5) * d]) + c[[0, 2]]
    floor = _ceiling(xz, shelters, float(c[1]))
    start, period = c[1] + h, h / v
    wet = PBRMaterial(base_color=color, emissive=tuple(0.55 * x for x in parse_color(color)), roughness=.3)

    def fall(t: float) -> State:
        y = start - ((t / period + _hash(i, 3)) % 1) * h
        tall = np.clip(np.minimum(y - floor, length), 0, None)
        return State(np.column_stack([xz[:, 0], np.maximum(y - tall / 2, floor), xz[:, 1]]), np.column_stack([np.where(tall > 0, 1.0, 0), tall, np.where(tall > 0, 1.0, 0)]))
    out = Group(name).add(Particles(Box((.008, 1, .008)), n, fall, wet, "drops"))
    if splashes:
        def ring(t: float) -> State:
            hit = (floor - c[1]) / h
            age = ((t / period + _hash(i, 3) + hit) % 1) * period / 0.28
            size = np.where(age < 1, .02 + .09 * age, 0)
            return State(np.column_stack([xz[:, 0], floor + .008, xz[:, 1]]), np.column_stack([size, size * .3 * (1 - np.minimum(age, 1)), size]))
        a = np.arange(12) * np.pi / 6
        torus = ops.tubes([np.column_stack([np.cos(a), 0 * a, np.sin(a)])[[*range(12), 0]]], .12, 4)
        out.add(Particles(Mesh(Geometry.from_arrays(torus[0], torus[1])), n, ring, wet, "splashes"))
    return out.set_ghost()


def snow(area: float | Sequence[float] = 8.0, count: int = 500, height: float = 5.0, speed: float = 0.8, center: VecLike = (0, 0, 0),
         shelters: Sequence[SceneNode] = (), size: float = 0.022, name: str = AutoName("snow")) -> Particles:
    """Drifting flakes."""
    w, d = _area(area)
    c, n = m3.vec(center, 3, "center"), int(m3.number(count, "count", minimum=1))
    h, v = m3.number(height, "height", above=0), m3.number(speed, "speed", above=0)
    i = np.arange(n)
    xz = np.column_stack([(_hash(i, 1) - .5) * w, (_hash(i, 2) - .5) * d]) + c[[0, 2]]
    floor = _ceiling(xz, shelters, float(c[1]))
    r = m3.number(size, "size", above=0) * (.6 + .8 * _hash(i, 4))

    def drift(t: float) -> State:
        y = c[1] + h - ((t * v * (.8 + .4 * _hash(i, 5)) / h + _hash(i, 3)) % 1) * h
        sway = .16 * np.sin(1.3 * t * (.7 + .6 * _hash(i, 6)) + 6.3 * _hash(i, 7)), .16 * np.cos(1.1 * t + 6.3 * _hash(i, 8))
        return State(np.column_stack([xz[:, 0] + sway[0], np.maximum(y, floor), xz[:, 1] + sway[1]]), np.where(y > floor - .3, r, 0))
    return Particles(Sphere(1, segments=8), n, drift, PBRMaterial(base_color="#ffffff", emissive="#8fa0b5", roughness=1), name)


def _burst(n: int, seconds: float, spread: float, speed: float, gravity: float, t: float, seed: int) -> tuple[Array, Array, Array]:
    """Thrown particles: positions, ages 0..1 and velocities."""
    age, life = _life(t, n, seconds)
    i = np.arange(n)
    a, b = 2 * np.pi * _hash(i, life, seed), np.sqrt(_hash(i, life, seed + 1)) * np.radians(spread)
    s = speed * (.6 + .4 * _hash(i, life, seed + 2))
    v = np.column_stack([np.sin(b) * np.cos(a), np.cos(b), np.sin(b) * np.sin(a)]) * s[:, None]
    tau = (age * seconds)[:, None]
    return v * tau - np.array([0, .5 * gravity, 0]) * tau ** 2, age, v - np.array([0, gravity, 0]) * tau


def fountain(at: VecLike = (0, 0, 0), height: float = 1.5, spread: float = 14.0, count: int = 500, size: float = 0.028, color: Any = "#9fd8ff",
             name: str = AutoName("fountain")) -> Particles:
    """Water thrown up that falls back to its starting height."""
    p, h = m3.vec(at, 3, "at"), m3.number(height, "height", above=0)
    speed = np.sqrt(2 * 9.81 * h)
    r = m3.number(size, "size", above=0)

    def spray(t: float) -> State:
        q, age, _ = _burst(count, 2 * speed / 9.81, spread, speed, 9.81, t, 11)
        return State(p + np.maximum(q, (-np.inf, 0, -np.inf)), r * (1 - .4 * age) * (q[:, 1] >= -1e-9))
    water = PBRMaterial(base_color=color, emissive=tuple(.3 * x for x in parse_color(color)), roughness=.05)
    return Particles(Sphere(1, segments=10), count, spray, water, name)


def sparks(at: VecLike = (0, 0, 0), speed: float = 3.0, spread: float = 60.0, count: int = 160, seconds: float = 0.8, color: Any = "#ffb347",
           floor: float = 0.0, name: str = AutoName("sparks")) -> Particles:
    """Glowing streaks, as from grinding metal. They go out at the height ``floor``."""
    p, v0 = m3.vec(at, 3, "at"), m3.number(speed, "speed", above=0)

    def fly(t: float) -> State:
        q, age, v = _burst(count, seconds, spread, v0, 6.0, t, 23)
        low = min(floor, float(p[1]))
        q = p + q
        thin = .006 * (1 - age) * (q[:, 1] >= low)
        q[:, 1] = np.maximum(q[:, 1], low)
        return State(q, np.column_stack([thin, .02 + .02 * np.linalg.norm(v, axis=1), thin]), ops.aim(v))
    return Particles(Box((1, 1, 1)), count, fly, PBRMaterial.glow(color, 2.5), name)


def fire(at: VecLike = (0, 0, 0), size: float = 0.5, count: int = 220, name: str = AutoName("fire")) -> Particles:
    """Stylised flames of ``size`` metres."""
    p, s = m3.vec(at, 3, "at"), m3.number(size, "size", above=0)
    i = np.arange(count)

    def burn(t: float) -> State:
        age, life = _life(t, count, .95)
        a, r = 2 * np.pi * _hash(i, life, 1), np.sqrt(_hash(i, life, 2)) * .32 * s
        lift = age * s * (1.25 - 1.3 * r / s) * (.8 + .4 * _hash(i, life, 3))
        pull = (1 - age) ** .6
        flick = .05 * s * age * np.sin(9 * t + 7 * lift / s + 6 * _hash(i, life, 4))
        q = np.column_stack([r * np.cos(a) * pull + flick, lift, r * np.sin(a) * pull + flick * .6])
        grow = s * .105 * np.minimum(1, 6 * age + .4) * (1 - age) ** .75
        return State(p + q, np.column_stack([grow, grow * 1.5, grow]), None, colorize(age, ["#fff6c0", "#ffd23c", "#ff8a1f", "#e8401c", "#7a1a10"], (0, 1)))
    out = Particles(Sphere(1, segments=10), count, burn, PBRMaterial(base_color="#ffffff", emissive="#b3480c", roughness=1), name)
    return out


def smoke(at: VecLike = (0, 0, 0), height: float = 2.0, width: float = 0.5, count: int = 70, seconds: float = 4.0, color: Any = "#8b9098",
          opacity: float = 0.22, name: str = AutoName("smoke")) -> Particles:
    """Soft puffs that rise, widen and thin out."""
    p, h, w = m3.vec(at, 3, "at"), m3.number(height, "height", above=0), m3.number(width, "width", above=0)
    i = np.arange(count)

    def rise(t: float) -> State:
        age, life = _life(t, count, seconds)
        a = 2 * np.pi * _hash(i, life, 1)
        r = w * (.12 + .5 * age) * _hash(i, life, 2)
        q = np.column_stack([r * np.cos(a) + .15 * w * np.sin(2 * age + t), age ** .85 * h, r * np.sin(a)])
        return State(p + q, w * (.12 + .42 * age) * np.minimum(1, 8 * age) * np.clip((1 - age) * 3, 0, 1))
    return Particles(Sphere(1, segments=14), count, rise, PBRMaterial(base_color=color, roughness=1, opacity=opacity), name)


def confetti(area: float | Sequence[float] = 4.0, count: int = 250, height: float = 4.0, speed: float = 1.0, center: VecLike = (0, 0, 0),
             name: str = AutoName("confetti")) -> Particles:
    """Tumbling coloured paper."""
    w, d = _area(area)
    c, h, v = m3.vec(center, 3, "center"), m3.number(height, "height", above=0), m3.number(speed, "speed", above=0)
    i = np.arange(count)
    colors = np.array([PBRMaterial.hue(k, 8).base_color for k in (_hash(i, 9) * 8).astype(int)])
    axis = np.column_stack([_hash(i, k) - .5 for k in (4, 5, 6)])
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    cross = np.zeros((count, 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    cross -= cross.transpose(0, 2, 1)

    def tumble(t: float) -> State:
        u = (t * v * (.7 + .6 * _hash(i, 3)) / h + _hash(i, 7)) % 1
        x = (_hash(i, 1) - .5) * w + .15 * np.sin(2.3 * t + 6 * _hash(i, 8))
        a = (3 + 5 * _hash(i, 10)) * t + 6 * _hash(i, 11)
        turn = np.eye(3) + np.sin(a)[:, None, None] * cross + (1 - np.cos(a))[:, None, None] * cross @ cross
        return State(c + np.column_stack([x, h * (1 - u), (_hash(i, 2) - .5) * d]), np.ones(count), turn, colors)
    return Particles(Box((.05, .003, .03)), count, tumble, PBRMaterial(roughness=.6), name)
