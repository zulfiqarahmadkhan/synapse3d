"""Things that grow: fur, grass and trees."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..core import math3d as m3
from ..core.errors import InvalidParameterError
from ..core.math3d import Array
from ..core.node import AutoName, Group, SceneNode
from ..materials.pbr import PBRMaterial, parse_color
from . import meshops as ops
from .mesh import Geometry, Mesh
from .tools import noise


def strands(roots: Array, ways: Array, normals: Array, lengths: Array, width: float, droop: Array, colors: Array, tips: Array,
            steps: int = 3, seed: int = 0) -> Geometry:
    """Thin tapering ribbons. ``ways`` are unit directions at the root, ``droop`` the bend at the tip in metres,
    ``normals`` what each strand is lit like."""
    n = len(roots)
    rng = np.random.default_rng(seed)
    side = np.cross(ways, rng.normal(size=(n, 3)))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    p, c = [], []
    for k in range(steps):
        u = k / steps
        mid = roots + ways * (lengths * u)[:, None] + droop * u * u
        half = side * width / 2 * (1 - 0.75 * u ** 1.5)
        p += [mid - half, mid + half]
        c += [colors + (tips - colors) * u] * 2
    p.append(roots + ways * lengths[:, None] + droop)
    c.append(tips)
    points = np.stack(p, axis=1)  # strand, point, xyz
    m = points.shape[1]
    f = []
    for k in range(steps - 1):
        a = 2 * k
        f += [[a, a + 1, a + 3], [a, a + 3, a + 2]]
    f.append([m - 3, m - 2, m - 1])
    faces = (np.array(f)[None] + (np.arange(n) * m)[:, None, None]).reshape(-1, 3)
    flat = points.reshape(-1, 3)
    return Geometry(flat, faces, np.repeat(normals, m, axis=0), flat[:, [0, 2]], np.arange(len(flat)), None, False,
                    np.clip(np.stack(c, axis=1).reshape(-1, 3), 0, 1))


def _mesh(g: Geometry, material: PBRMaterial, name: str) -> Mesh:
    out = Mesh(g, material, name)
    out.kind = "fur"
    out.allow_floating = True
    return out.set_ghost()


def grow_fur(skin: Mesh, length: float = 0.03, density: float = 60_000, width: float | None = None, color: Any = None, tips: Any = None,
             comb: tuple[float, float, float] = (0.0, -0.8, 0.0), curl: float = 0.25, seed: int = 0, avoid: Sequence[SceneNode] = (),
             name: str = AutoName("fur")) -> Mesh:
    """Cover ``skin`` with fur that belongs to it and moves with it. Returns the fur.

    ``density`` counts strands per square metre and ``length`` is in metres, both at the present size. ``comb`` pushes
    the strands in a world direction, ``curl`` makes them untidy, and ``avoid`` keeps them clear of eyes and noses.
    Shapes that bend (cloth, people) cannot grow fur; layout checks ignore it.
    """
    matrix = skin.world_matrix
    v, f = skin.geometry.welded
    v = m3.transform_points(matrix, v)
    _, area = ops.face_normals(v, f)
    long, per = m3.number(length, "length", above=0), m3.number(density, "density", above=0)
    count = max(1, round(float(area.sum()) * per))
    if count > 2_000_000:
        raise InvalidParameterError("That is too much fur.", strands=count, suggestion="Lower density, or cover a smaller object.")
    roots, normal, face = ops.sample(v, f, count, seed)
    smooth = ops.vertex_normals(v, f)[f[face]].mean(axis=1)
    normal = np.where(np.linalg.norm(smooth, axis=1, keepdims=True) > 0.1, smooth, normal)
    if np.linalg.det(matrix[:3, :3]) < 0:
        normal = -normal
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    keep = np.ones(count, dtype=bool)
    for x in avoid:
        b = x.bounds
        keep &= (((roots - b.center) / (b.size / 2 + 0.35 * long)) ** 2).sum(axis=1) > 1
    roots, normal = roots[keep], normal[keep]
    n = len(roots)
    rng = np.random.default_rng(seed + 1)
    push = np.asarray(m3.vec(comb, 3, "comb"))
    push = push - normal * (normal @ push)[:, None]  # along the skin
    way = normal * 0.75 + push * 0.5 + rng.normal(size=(n, 3)) * curl * 0.5
    low = (way * normal).sum(axis=1)
    way += normal * np.maximum(0.15 - low, 0)[:, None]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    lengths = long * rng.uniform(0.6, 1.1, n) * (1 + 0.25 * noise(roots / (6 * long), seed))
    base = np.array(parse_color(color)) if color is not None else np.array(skin.material.base_color)
    end = np.array(parse_color(tips)) if tips is not None else np.clip(base * 1.12 + 0.05, 0, 1)
    vary = rng.normal(1, 0.10, (n, 1)) * (1 + 0.12 * noise(roots / (8 * long), seed + 2))[:, None]
    droop = push * (lengths * 0.55)[:, None] + rng.normal(size=(n, 3)) * (long * curl * 0.35)
    g = strands(roots, way, normal, lengths, width or max(0.0006, long * 0.045), droop, base * 0.62 * vary, end * vary, seed=seed)
    back = np.linalg.inv(matrix)
    local = Geometry(m3.transform_points(back, g.positions), g.faces, _unit(g.normals @ matrix[:3, :3]), g.uvs, g.source, None, False, g.colors)
    out = _mesh(local, PBRMaterial(roughness=0.55, sheen=0.5), name)
    skin.add(out)
    return out


def _unit(v: Array) -> Array:
    return np.asarray(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))


def grass(size: float | tuple[float, float] = 6.0, blades: int = 60_000, height: float = 0.16, color: Any = "#4f7a2a", tips: Any = "#a9bd5a",
          flowers: int = 0, seed: int = 0, clear: Sequence[tuple[float, float, float]] = (), ground: Mesh | None = None,
          name: str = AutoName("grass")) -> Mesh:
    """Patch of grass around the origin. ``clear`` lists bare circles as (x, z, radius).

    With ``ground`` the blades stand on that mesh, e.g. a terrain at its present place.
    """
    w, d = m3.vec([size] * 2 if np.isscalar(size) else size, 2, "size")
    n = int(m3.number(blades, "blades", minimum=1, maximum=2_000_000))
    rng = np.random.default_rng(seed)
    p = np.column_stack([rng.uniform(-w / 2, w / 2, n), np.zeros(n), rng.uniform(-d / 2, d / 2, n)])
    keep = np.ones(n, dtype=bool)
    for x, z, r in clear:
        keep &= np.hypot(p[:, 0] - x, p[:, 2] - z) > r * rng.uniform(0.85, 1.2, n)
    p = p[keep]
    n = len(p)
    up = np.tile([0.0, 1.0, 0.0], (n, 1))
    if ground is not None:
        from .bvh import build, ray_cast

        v, f = ground.geometry.welded
        tri = m3.transform_points(ground.world_matrix, v)[f]
        high = float(tri[..., 1].max()) + 1
        t, hit = ray_cast(tri, p + (0, high, 0), np.tile([0.0, -1.0, 0.0], (n, 1)), build(tri))
        p, up, hit = p[hit >= 0], up[hit >= 0], hit[hit >= 0]
        p[:, 1] = high - t[np.isfinite(t)]
        up = _unit(np.cross(tri[hit, 1] - tri[hit, 0], tri[hit, 2] - tri[hit, 0]))
        up *= np.sign(up[:, 1:2])
        n = len(p)
    patch = noise(p / 0.9, seed)
    tall = m3.number(height, "height", above=0) * rng.uniform(0.45, 1.15, n) * (1 + 0.35 * patch)
    way = _unit(up + rng.normal(size=(n, 3)) * (0.28, 0.0, 0.28))
    lean = rng.normal(size=(n, 3)) * (0.38, 0.0, 0.38) * tall[:, None] + (0.12 * height, 0, 0) - np.outer(tall * 0.12, (0, 1, 0))
    a, b = np.array(parse_color(color)), np.array(parse_color(tips))
    vary = rng.normal(1, 0.12, (n, 1)) * (1 + 0.15 * noise(p / 0.35, seed + 1))[:, None]
    g = strands(p, way, _unit(up + 0.35 * rng.normal(size=(n, 3))), tall, height * 0.045, lean, a * 0.45 * vary, b * vary, 4, seed)
    out = _mesh(g, PBRMaterial(roughness=0.7, sheen=0.12), name)
    if flowers:
        i = rng.choice(n, min(int(flowers), n), replace=False)
        top = p[i] + way[i] * tall[i, None] + lean[i] + (0, 0.01, 0)
        petals = _leaves(top, _unit(up[i] + rng.normal(size=(len(i), 3)) * 0.3), height * 0.10, rng, 5)
        tint = np.array([parse_color(c) for c in ("#fff7e8", "#ffd84a", "#f59ac0", "#b79cf0")])[rng.integers(0, 4, len(i))]
        bloom = Geometry(petals[0], petals[1], petals[2], petals[0][:, [0, 2]], np.arange(len(petals[0])), None, False, np.repeat(tint, len(petals[0]) // len(i), axis=0))
        out.add(_mesh(bloom, PBRMaterial(roughness=0.6, sheen=0.3), "flowers"))
    return out


def _leaves(centers: Array, facing: Array, size: float | Array, rng: np.random.Generator, petals: int = 1) -> tuple[Array, Any, Array]:
    """Leaf shapes (two folded triangles each): points, faces and normals."""
    n = len(centers)
    side = _unit(np.cross(facing, rng.normal(size=(n, 3))))
    other = np.cross(facing, side)
    size = np.broadcast_to(np.asarray(size, dtype=np.float64), (n,))[:, None]
    pts = []
    for k in range(petals):
        a = 2 * np.pi * k / petals
        out = side * np.cos(a) + other * np.sin(a)
        across = -side * np.sin(a) + other * np.cos(a)
        wide = 0.42 if petals == 1 else 0.5
        start = -out * size * (0.5 if petals == 1 else 0)
        pts += [start, start + (out * 0.55 + across * wide) * size + facing * size * 0.12, start + out * size, start + (out * 0.55 - across * wide) * size + facing * size * 0.12]
    p = (np.stack(pts, axis=1) + centers[:, None]).reshape(-1, 3)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    f = np.concatenate([f + 4 * k for k in range(petals)])
    return p, (f[None] + (np.arange(n) * 4 * petals)[:, None, None]).reshape(-1, 3), np.repeat(facing, 4 * petals, axis=0)


def tree(height: float = 5.0, kind: str = "oak", leaves: int = 20_000, color: Any = None, seed: int = 0, name: str = AutoName("tree")) -> Group:
    """Tree with bark and separate leaves: ``oak``, ``birch``, ``pine``, ``autumn`` or ``bare``. Its foot is at y = 0."""
    looks: dict[str, tuple[str, str]] = {"oak": ("#4d7a2c", "#7d9a3c"), "birch": ("#7fa03a", "#b6c254"), "pine": ("#1f4a30", "#3f6e42"),
                                         "autumn": ("#c2571a", "#eda52c"), "bare": ("#000000", "#000000")}
    if kind not in looks:
        raise InvalidParameterError(f"Unknown tree '{kind}'.", suggestion=f"Use one of {sorted(looks)}.")
    h = m3.number(height, "height", above=0)
    rng = np.random.default_rng(seed)
    lines: list[Array] = []
    radii: list[Array] = []
    ends: list[Array] = []

    def branch(p: Array, way: Array, length: float, radius: float, level: int) -> None:
        steps = 9 if level == 0 else 6
        points, d = [p], way
        for _ in range(steps):
            d = d + rng.normal(size=3) * (0.05 if level == 0 else 0.16) + np.array([0, 0.05 if level else 0.0, 0])
            d = d / np.linalg.norm(d)
            points.append(points[-1] + d * length / steps)
        line = np.array(points)
        end = 0.25 if level < 3 else 0.35
        lines.append(line)
        radii.append(radius * np.linspace(1, end, steps + 1) * (1 + (0.7 * np.exp(-np.arange(steps + 1) * 1.6) if level == 0 else 0)))
        if level >= 2:
            ends.append(line[2:])
        if level == 3:
            return
        count = (7, 5, 4)[level]
        for k in range(count):
            u = (0.38 if level == 0 else 0.3) + (0.62 if level == 0 else 0.7) * (k + rng.uniform(0.2, 0.9)) / count
            i = min(int(u * steps), steps - 1)
            q = line[i] + (line[i + 1] - line[i]) * (u * steps - i)
            around = rng.uniform(0, 2 * np.pi) if level else 2.4 * k + rng.uniform(-0.4, 0.4)
            t = line[i + 1] - line[i]
            t = t / np.linalg.norm(t)
            x = np.cross(t, (0.3, 0.1, 0.9))
            x /= np.linalg.norm(x)
            out = x * np.cos(around) + np.cross(t, x) * np.sin(around)
            angle = np.radians(rng.uniform(38, 62))
            branch(q, t * np.cos(angle) + out * np.sin(angle), length * rng.uniform(0.5, 0.66) * (1.1 - 0.45 * u), radius * (1 - 0.7 * u) * 0.62, level + 1)
    if kind == "pine":
        trunk = np.column_stack([np.zeros(10), np.linspace(0, h, 10), np.zeros(10)])
        lines.append(trunk)
        radii.append(np.linspace(0.028 * h, 0.003 * h, 10))
        for y in np.linspace(0.14, 0.97, 26):
            for _ in range(7):
                a, reach = rng.uniform(0, 2 * np.pi), h * 0.27 * (1.02 - y) * rng.uniform(0.75, 1.1)
                u = np.linspace(0, 1, 7)[:, None]
                line = np.array([0, y * h, 0]) + u * reach * np.array([np.cos(a), 0.12, np.sin(a)]) - u ** 2 * np.array([0, 0.38 * reach, 0])
                lines.append(line)
                radii.append(np.linspace(0.006 * h, 0.001 * h, 7))
                ends.append(line[1:])
    else:
        branch(np.zeros(3), np.array([0.02, 1, 0.01]), h * 0.72, h * 0.026, 0)
    vs, fs, base = [], [], 0
    for line, r in zip(lines, radii, strict=True):
        f: Any
        v, f, src, _ = ops.tubes([line], 1.0, 10 if len(line) > 8 else 6)
        vs.append(line[src] + (v - line[src]) * r[src, None])
        fs.append(f + base)
        base += len(v)
    bark = PBRMaterial.surface("bark", 0.09 * h) if kind != "birch" else PBRMaterial(base_color="#d9d4c8", roughness=0.8)
    out = Group(name).add(Mesh(Geometry.from_arrays(np.vstack(vs), np.vstack(fs), crease=80), bark, "wood"))
    if kind != "bare" and leaves:
        n = int(m3.number(leaves, "leaves", minimum=0, maximum=1_000_000))
        twigs = np.concatenate(ends)
        at = twigs[rng.integers(0, len(twigs), n)]
        dark, light = (np.array(parse_color(c)) for c in ((color, color) if color is not None else looks[kind]))
        mix = rng.random((n, 1)) * 0.7 + 0.3 * (at[:, 1:2] / h)
        tint = (dark + (light - dark) * mix) * rng.normal(1, 0.1, (n, 1))
        middle = np.array([0, 0.62 * h, 0])
        if kind == "pine":
            away = _unit(at * (1, 0, 1) + rng.normal(size=(n, 3)) * 0.10 * h + (0, 0.05 * h, 0))
            g = strands(at, away, _unit(away + (0, 0.8, 0)), h * 0.045 * rng.uniform(0.6, 1.2, n), h * 0.004, rng.normal(size=(n, 3)) * h * 0.004, tint * 0.7, tint, 2, seed)
        else:
            at = at + rng.normal(size=(n, 3)) * 0.028 * h
            facing = _unit(_unit(at - middle) * 0.6 + rng.normal(size=(n, 3)) * 0.55 + (0, 0.5, 0))
            p, f, _ = _leaves(at, facing, h * 0.019 * rng.uniform(0.7, 1.3, n), rng)
            soft = np.repeat(_unit(_unit(at - middle) + facing * 0.8), 4, axis=0)  # the crown is lit as one round shape
            g = Geometry(p, f, soft, p[:, [0, 2]], np.arange(len(p)), None, False, np.clip(np.repeat(tint, 4, axis=0), 0, 1))
        out.add(_mesh(g, PBRMaterial(roughness=0.5, sheen=0.25), "leaves"))
    out.fixed = True
    return out


def rock(size: float = 0.6, seed: int = 0, material: PBRMaterial | None = None, name: str = AutoName("rock")) -> Mesh:
    """Weathered stone resting on y = 0."""
    from .primitives import Sphere

    s = m3.number(size, "size", above=0)
    rng = np.random.default_rng(seed)
    ball = Sphere(s / 2, segments=48).displace(lambda p: s * (0.16 * noise(p / s * 2.2, seed) + 0.05 * noise(p / s * 7, seed + 1)), detail=0.025)
    shape = rng.uniform(0.75, 1.25, 3) * (1, 0.62, 1)
    v, f = ball.geometry.welded
    v = v * shape
    v[:, 1] -= v[:, 1].min()
    out = Mesh(Geometry.from_arrays(v, f, crease=50, watertight=True), material or PBRMaterial.surface("concrete", s * 1.4), name)
    out.kind = "rock"
    out.fixed = True
    return out


__all__ = ["grass", "grow_fur", "rock", "strands", "tree"]
