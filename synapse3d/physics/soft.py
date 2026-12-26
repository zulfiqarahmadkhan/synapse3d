"""Cloth, ropes and soft bodies: position-based dynamics (XPBD) with collisions, baked into the timeline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..animation.actions import NodeAction
from ..core import math3d as m3
from ..core.errors import InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import SceneNode
from ..geometry import meshops as ops
from ..geometry.fields import Volume, grid_faces
from ..geometry.mesh import Geometry, Mesh
from ..materials.pbr import PBRMaterial

if TYPE_CHECKING:
    from ..animation.timeline import Span
    from ..core.scene import Scene

Pins = Sequence[str] | Callable[[Array], Any] | None


class Cloth(Mesh):
    """Flat sheet of fabric lying in the XZ plane (or hanging upright), ready for :meth:`Scene.simulate_soft`."""

    kind = "cloth"

    def __init__(self, size: tuple[float, float] = (1.0, 1.0), material: PBRMaterial | str | None = None,
                 name: str | None = None, resolution: int = 28, upright: bool = False) -> None:
        w, d = m3.vec(size, 2, "size")
        if min(w, d) <= 0:
            raise InvalidParameterError("Cloth sizes must be positive.", suggestion="Use metres, e.g. (1, 1).")
        k = int(m3.number(resolution, "resolution", minimum=2, maximum=120))
        nx, nz = max(2, round(k * w / max(w, d))) + 1, max(2, round(k * d / max(w, d))) + 1
        x, z = np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(-d / 2, d / 2, nz), indexing="ij")
        flat = np.zeros(x.size)
        p = np.column_stack([x.ravel(), -z.ravel(), flat] if upright else [x.ravel(), flat, z.ravel()])
        super().__init__(Geometry.from_arrays(p, grid_faces(nx, nz)), None, name)
        if material is not None:
            self.material = material
        self.allow_floating = True
        i = np.arange(nx * nz).reshape(nx, nz)
        self.corners: dict[str, NDArray[np.int64]] = {
            "back_left": i[:1, 0], "back_right": i[-1:, 0], "front_left": i[:1, -1], "front_right": i[-1:, -1],
            "back": i[:, 0], "front": i[:, -1], "left": i[0], "right": i[-1]}
        for new, old in (("top_left", "back_left"), ("top_right", "back_right"), ("bottom_left", "front_left"),
                         ("bottom_right", "front_right"), ("top", "back"), ("bottom", "front")):
            self.corners[new] = self.corners[old]


class Rope(Mesh):
    """Round cord from ``start`` to ``end``. ``slack`` makes it longer than the gap, so it sags."""

    kind = "rope"

    def __init__(self, start: VecLike, end: VecLike, radius: float = 0.012, slack: float = 0.1,
                 material: PBRMaterial | str | None = None, name: str | None = None, segments: int = 40) -> None:
        a, b = m3.vec(start, 3, "start"), m3.vec(end, 3, "end")
        n = int(m3.number(segments, "segments", minimum=3, maximum=400)) + 1
        u = np.linspace(0, 1, n)[:, None]
        self.points = a + (b - a) * u
        self.stretch = 1 + m3.number(slack, "slack", minimum=0)
        self.radius = m3.number(radius, "radius", above=0)
        v, f, self._ring, _ = ops.tubes([self.points], self.radius)
        super().__init__(Geometry.from_arrays(v, f, crease=80), None, name)
        if material is not None:
            self.material = material
        self.allow_floating = True
        self.corners = {"start": np.array([0]), "end": np.array([n - 1])}

    def around(self, points: Array) -> Array:
        """Tube vertices for new centre points."""
        return ops.tubes([points], self.radius)[0]


class _Collider:
    """Distance to one scene object, following its motion."""

    def __init__(self, node: Mesh, known: dict[bytes, Volume]) -> None:
        self.node = node
        self.known = known  # distance grids by shape, because characters repeat the same ball many times
        self.flat = node.kind == "plane" or not node.geometry.watertight
        self.volume: Volume | None = None
        self.update()

    def update(self) -> None:
        self.matrix = self.node.world_matrix
        self.inverse = np.linalg.inv(self.matrix)
        self.box = self.node.bounds

    def push(self, p: Array, gap: float) -> tuple[NDArray[np.int64], Array, Array]:
        """Points that are too close, their outward direction and how far to move them."""
        near = np.flatnonzero(((p > self.box.min - gap) & (p < self.box.max + gap)).all(axis=1)) if not self.flat else np.flatnonzero(
            ((p > self.box.min - gap) & (p < self.box.max + gap))[:, [0, 2]].all(axis=1))
        if not len(near):
            return near, p[:0], np.zeros(0)
        local = m3.transform_points(self.inverse, p[near])
        if self.flat:
            up = m3.normalize(self.matrix[:3, 1])
            d = (p[near] - self.matrix[:3, 3]) @ up
            hit = (d < gap) & (d > -0.5)
            return near[hit], np.repeat(up[None], hit.sum(), axis=0), gap - d[hit]
        if self.volume is None:  # measured when something first comes close
            key = b"".join(np.ascontiguousarray(a).tobytes() for a in self.node.geometry.welded)
            if key not in self.known:
                self.known[key] = Volume.from_mesh(self.node, 28, margin=3)
            self.volume = self.known[key]
        n = self.volume.gradient(local) @ self.inverse[:3, :3]
        steep = np.maximum(np.linalg.norm(n, axis=1), 1e-12)
        d = self.volume.sample(local) / steep  # right for stretched shapes too
        hit = d < gap
        return near[hit], (n / steep[:, None])[hit], (gap - d)[hit]


def _groups(pairs: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """Split constraints into batches that share no point, so each batch can be solved at once."""
    used: dict[int, int] = {}
    color = np.zeros(len(pairs), dtype=np.int64)
    for i, (a, b) in enumerate(pairs.tolist()):
        busy = used.get(a, 0) | used.get(b, 0)
        c = (~busy & (busy + 1)).bit_length() - 1
        color[i] = c
        used[a] = used.get(a, 0) | 1 << c
        used[b] = used.get(b, 0) | 1 << c
    return [np.flatnonzero(color == c) for c in range(int(color.max()) + 1)]


def simulate_soft(scene: Scene, mesh: Mesh, duration: float = 3.0, pins: Pins = None, follow: SceneNode | None = None,
                  wind: VecLike = (0, 0, 0), stretch: float = 0.0, bend: float = 0.5, pressure: float = 0.0,
                  damping: float = 0.4, friction: float = 0.4, colliders: Sequence[SceneNode] | None = None,
                  thickness: float = 0.008, substeps: int = 14, at: float | None = None) -> Span:
    """Let gravity, wind and the other objects move a cloth, rope or soft closed mesh, and bake the motion.

    ``pins`` holds points still: names from ``cloth.corners`` / ``rope.corners`` or a function that marks world
    points. ``substeps`` counts small time steps per 1/30 second. Pinned points travel with ``follow`` when given. ``stretch`` 0 is stiff and 1 is rubbery, ``bend`` 0 is
    stiff and 1 is limp. ``pressure`` above 0 inflates closed meshes: 1 keeps the volume. The cloth does not
    collide with itself.
    """
    if mesh.scene is not scene:
        raise InvalidParameterError(f"'{mesh.name}' is not in this scene.", suggestion="Call .add_to(scene) first.")
    d = m3.number(duration, "duration", above=0, maximum=600)
    give = m3.number(stretch, "stretch", minimum=0, maximum=1)
    limp = m3.number(bend, "bend", minimum=0, maximum=1)
    if pressure and not mesh.geometry.watertight:
        raise InvalidParameterError("Only closed meshes can hold pressure.", suggestion="Use pressure=0 or mesh.repair().")
    mesh.set_floating()
    start = scene.timeline.cursor if at is None else m3.number(at, "at", minimum=0)
    before = scene.time
    scene.evaluate(start)
    try:
        frames = _run(scene, mesh, start, d, pins, follow, m3.vec(wind, 3, "wind"), give, limp, m3.number(pressure, "pressure", minimum=0),
                      m3.number(damping, "damping", minimum=0), m3.number(friction, "friction", minimum=0, maximum=1), colliders,
                      m3.number(thickness, "thickness", minimum=0), int(m3.number(substeps, "substeps", minimum=1, maximum=200)))
    finally:
        scene.evaluate(before)
    base = mesh.geometry
    spread = np.asarray if isinstance(mesh, Rope) else base.lift
    skin = mesh.around if isinstance(mesh, Rope) else (lambda p: p)
    index = np.asarray(base.source) if isinstance(mesh, Rope) else None
    cache: dict[int, Geometry] = {}

    def shape(tau: float) -> Geometry:
        x = min(tau * scene.fps, len(frames) - 1)
        i = min(int(x), len(frames) - 2)
        key = round(x * 1024)
        if key not in cache:
            if len(cache) > 8:
                cache.clear()
            v = skin(frames[i] + (frames[i + 1] - frames[i]) * (x - i))
            cache[key] = base.deformed(v[index] if index is not None else spread(v))
        return cache[key]
    return scene.timeline.schedule(NodeAction(mesh, d, "simulate_soft", lambda: {"geometry": shape}), at)


def _run(scene: Scene, mesh: Mesh, start: float, duration: float, pins: Pins, follow: SceneNode | None, wind: Array,
         give: float, limp: float, pressure: float, damping: float, friction: float,
         colliders: Sequence[SceneNode] | None, gap: float, substeps: int) -> Array:
    matrix = mesh.world_matrix
    inverse = np.linalg.inv(matrix)
    if isinstance(mesh, Rope):
        p = m3.transform_points(matrix, mesh.points)
        i = np.arange(len(p))
        faces = np.zeros((0, 3), dtype=np.int64)
        pairs = np.vstack([np.column_stack([i[:-1], i[1:]]), np.column_stack([i[:-2], i[2:]])])
        rest = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1) * mesh.stretch
        soft = np.concatenate([np.zeros(len(p) - 1), np.full(len(p) - 2, 1.0)])
        gap = max(gap, mesh.radius)
        p = p + np.random.default_rng(0).normal(scale=1e-5, size=p.shape)  # a straight cord needs a nudge to sag
    else:
        v, faces = mesh.geometry.welded
        p = m3.transform_points(matrix, v)
        e, index, count = ops.edges(faces)
        order = np.argsort(index.ravel(), kind="stable")
        ids = index.ravel()[order]
        j = np.flatnonzero(ids[1:] == ids[:-1])
        far = faces[:, [2, 0, 1]].ravel()
        across = np.column_stack([far[order[j]], far[order[j + 1]]])  # the two points facing each other over an edge
        pairs = np.vstack([e, across])
        rest = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
        soft = np.concatenate([np.zeros(len(e)), np.ones(len(across))])
    n = len(p)
    held = np.zeros(n, dtype=bool)
    if callable(pins):
        held = np.asarray(pins(p.copy()), dtype=bool)
    elif pins is not None:
        names = getattr(mesh, "corners", {})
        for name in [pins] if isinstance(pins, str) else pins:
            if name not in names:
                raise InvalidParameterError(f"Unknown pin '{name}'.", suggestion=f"Use one of {sorted(names)} or a function of the points.")
            held[names[name]] = True
    if held.shape != (n,):
        raise InvalidParameterError("The pin function must return one True/False per point.", suggestion="e.g. lambda p: p[:, 1] > 1.")
    w = np.where(held, 0.0, 1.0)
    area = np.full(n, 1.0 / n)
    if len(faces):
        area = np.bincount(faces.ravel(), np.repeat(ops.face_normals(p, faces)[1] / 3, 3), n)
        w *= area.mean() / np.maximum(area, 1e-12)
    substeps = max(1, round(substeps * 30 / scene.fps))  # the same small time step at every frame rate
    dt = 1 / scene.fps / substeps
    # softness 0..1 to compliance on a logarithmic scale that suits points of unit weight
    alpha = np.where(soft > 0, 0.0 if limp == 0 else 10 ** (-5 + 5 * limp), 0.0 if give == 0 else 10 ** (-6 + 4 * give)) / dt ** 2
    keep = np.flatnonzero(rest > 1e-9)
    pairs, rest, alpha = pairs[keep], rest[keep], alpha[keep]
    batches = []
    for g in _groups(pairs):
        a, b = pairs[g].T
        total = w[a] + w[b]
        ok = total > 0
        g, a, b, total = g[ok], a[ok], b[ok], total[ok]
        if len(g):
            batches.append((a, b, rest[g], (w[a] / total)[:, None], (w[b] / total)[:, None], total / (total + alpha[g])))
    volume0 = _volume(p, faces) if pressure else 0.0
    targets = [o for o in (scene.objects if colliders is None else colliders)]
    known: dict[bytes, Volume] = {}
    solids = [_Collider(m, known) for o in targets for m in o.meshes() if m is not mesh and m.visible and not m.ghost and m.kind != "cloth"]
    anchor = np.linalg.inv(follow.world_matrix) if follow is not None else None
    grip = p[held].copy()
    vel = np.zeros_like(p)
    frames = [m3.transform_points(inverse, p)]
    total_frames = int(np.ceil(duration * scene.fps)) + 1
    slow = np.exp(-damping * dt)
    gravity = np.array([0, -9.81, 0]) * dt
    for frame in range(1, total_frames + 1):
        before = p[held].copy()
        if solids or follow is not None:
            scene.evaluate(start + frame / scene.fps)
            for s in solids:
                s.update()
        goal = grip if anchor is None or follow is None else m3.transform_points(follow.world_matrix @ anchor, grip)
        gust = wind * (1 + 0.5 * np.sin(2.1 * frame / scene.fps) + 0.35 * np.sin(5.3 * frame / scene.fps + 1))
        push = np.zeros_like(p)
        if len(faces) and np.any(wind):  # wind presses on each face according to how squarely it is hit
            t = p[faces]
            normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2
            air = gust - vel[faces].mean(axis=1)
            force = normal * np.einsum("ij,ij->i", normal, air)[:, None] / np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
            for c in range(3):
                np.add.at(push, faces[:, c], force / 3)
            push *= 6.0 * dt / np.maximum(area, 1e-12)[:, None]
            size = np.linalg.norm(push, axis=1, keepdims=True)
            push *= np.minimum(1, 40 * dt / np.maximum(size, 1e-12))
        elif np.any(wind):
            push[:] = gust * 0.6 * dt
        for step in range(1, substeps + 1):
            old = p
            vel = (vel + gravity + push) * slow
            p = p + vel * dt * (w > 0)[:, None]
            p[held] = before + (goal - before) * step / substeps
            for a, b, length, wa, wb, k in batches:
                e = p[b] - p[a]
                now = np.sqrt(np.einsum("ij,ij->i", e, e))
                e *= (k * (1 - length / np.maximum(now, 1e-12)))[:, None]
                p[a] += e * wa
                p[b] -= e * wb
            if pressure:
                p = _inflate(p, faces, w, volume0 * pressure)
            for s in solids:
                i, normal, depth = s.push(p, gap)
                if len(i):
                    move = p[i] - old[i]
                    slide = move - normal * np.einsum("ij,ij->i", move, normal)[:, None]
                    p[i] += (normal * depth[:, None] - slide * friction) * (w[i] > 0)[:, None]
            vel = (p - old) / dt
            speed = np.sqrt(np.einsum("ij,ij->i", vel, vel)).max()
            if speed > 60:
                vel *= 60 / speed
        frames.append(m3.transform_points(inverse, p))
    return np.array(frames)


def _volume(p: Array, f: Any) -> float:
    return float(np.einsum("ij,ij->", p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])) / 6)


def _inflate(p: Array, f: Any, w: Array, goal: float) -> Array:
    """Move points outward or inward until the enclosed volume equals ``goal``."""
    a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    grad = np.zeros_like(p)
    for corner, g in ((0, np.cross(b, c)), (1, np.cross(c, a)), (2, np.cross(a, b))):
        for k in range(3):
            grad[:, k] += np.bincount(f[:, corner], g[:, k], len(p)) / 6
    size = float((w * np.einsum("ij,ij->i", grad, grad)).sum())
    return p + grad * (w * (goal - _volume(p, f)) / max(size, 1e-18))[:, None]
