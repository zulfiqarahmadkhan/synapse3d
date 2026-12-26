"""Ready-made composites. Each returns a Group whose bottom is at y = 0 and whose front faces +Z."""

from __future__ import annotations

import numpy as np

from ..core import math3d as m3
from ..core.errors import InvalidParameterError
from ..core.node import AutoName, Group
from ..materials.pbr import PBRMaterial as M
from .builders import Extrude, Sweep, circle
from .grow import grass, rock, tree
from .mesh import Geometry, Mesh, solid_from_arrays
from .primitives import Box, Cone, Cylinder, RoundedBox, Sphere


def table(width: float = 1.4, depth: float = 0.8, height: float = 0.75, material: M | None = None,
          leg_material: M | None = None, name: str = AutoName("table")) -> Group:
    """Four-legged table."""
    thick = 0.04
    h = m3.number(height, "height", above=thick)
    top = RoundedBox((width, thick, depth), 0.012, material or M.wood("oak"), "top").translate(y=h - thick / 2)
    leg = Cylinder(0.025, h - thick, leg_material or M.metal("brushed_steel"))
    return Group(name).add(top).add_legs(leg, inset=0.05)


def chair(width: float = 0.45, depth: float = 0.45, seat_height: float = 0.45, back_height: float = 0.45,
          material: M | None = None, name: str = AutoName("chair")) -> Group:
    """Chair with a slatted back; it faces +Z."""
    mat = material or M.wood("walnut")
    h = m3.number(seat_height, "seat_height", above=0.05)
    out = Group(name).add(RoundedBox((width, 0.04, depth), 0.012, mat, "seat").translate(y=h - 0.02))
    out.add_legs(Box((0.035, h - 0.04, 0.035), mat), inset=0.015)
    z = -depth / 2 + 0.03
    for side, x in (("left", -width / 2 + 0.03), ("right", width / 2 - 0.03)):
        out.add(Box((0.03, back_height, 0.03), mat, f"post_{side}").translate(x, h + back_height / 2, z))
    for i, f in enumerate((0.45, 0.7, 0.95)):
        out.add(Box((width - 0.09, 0.06, 0.018), mat, f"slat_{i + 1}").translate(0, h + back_height * f - 0.03, z))
    return out


def bookshelf(width: float = 0.8, height: float = 1.6, depth: float = 0.3, shelves: int = 4, books: bool = True,
              seed: int = 0, material: M | None = None, name: str = AutoName("bookshelf")) -> Group:
    """Open shelf, optionally filled with books."""
    n = int(m3.number(shelves, "shelves", minimum=1, maximum=20))
    mat, t = material or M.wood("birch"), 0.022
    out = Group(name)
    for side, x in (("left", -width / 2 + t / 2), ("right", width / 2 - t / 2)):
        out.add(Box((t, height, depth), mat, f"side_{side}").translate(x, height / 2))
    out.add(Box((width - 2 * t, height, 0.008), mat, "back").translate(0, height / 2, -depth / 2 + 0.004))
    step = (height - t) / n
    rng = np.random.default_rng(seed)
    for i in range(n + 1):
        out.add(Box((width - 2 * t, t, depth - 0.008), mat, f"shelf_{i + 1}").translate(0, t / 2 + i * step, 0.004))
        if not books or i == n:
            continue
        x, k = -width / 2 + t + 0.01, 0
        limit = width / 2 - t - rng.uniform(0.05, 0.25)
        while True:
            w = rng.uniform(0.018, 0.045)
            if x + w > limit:
                break
            h, d = rng.uniform(0.62, 0.88) * (step - t), rng.uniform(0.6, 0.8) * depth
            out.add(Box((w, h, d), M.hue(int(rng.integers(12)), 12).with_(roughness=0.7), f"book_{i + 1}_{k + 1}")
                    .translate(x + w / 2, t + i * step + h / 2, 0))
            x, k = x + w + 0.0015, k + 1
    return out


def lamp(height: float = 0.45, shade: M | None = None, metal: M | None = None, name: str = AutoName("lamp")) -> Group:
    """Desk lamp. Add ``Light("point")`` at its ``bulb`` socket to light the scene."""
    h = m3.number(height, "height", above=0.15)
    steel = metal or M.metal("brass")
    top = h - 0.16
    cover = Cone(0.13, 0.16, top_radius=0.075).subtract(Cone(0.127, 0.17, top_radius=0.0715))
    return (Group(name)
            .add(Cylinder(0.075, 0.018, steel, "base").translate(y=0.009),
                 Cylinder(0.008, top + 0.04, steel, "stem").translate(y=0.018 + (top + 0.04) / 2),
                 cover.with_material(shade or M.matte("#f3e9d2").with_(emissive="#6b5a35")).named("shade").translate(y=top + 0.08),
                 Sphere(0.03, M.glow("#ffe9b0", 1.5), "bulb").translate(y=top + 0.08))
            .add_socket("bulb", (0, top + 0.08, 0)))


def room(width: float = 5.0, depth: float = 4.0, height: float = 2.6, wall_material: M | None = None,
         floor_material: M | None = None, window: bool = True, name: str = AutoName("room")) -> Group:
    """Floor, back wall and left wall, open toward the camera. Fixed; the floor's top is at y = 0.

    Place furniture with ``obj.place_on(room.floor)``, reachable as ``room.children[0]``.
    """
    wall = wall_material or M.matte("#d9d4c7")
    t = 0.1
    out = Group(name).set_fixed()
    out.add(Box((width + t, t, depth + t), floor_material or M.wood("oak", 1.6), "floor").translate(-t / 2, -t / 2, -t / 2))
    out.add(Box((width + t, height, t), wall, "wall_back").translate(-t / 2, height / 2, -depth / 2 - t / 2))
    left: Mesh = Box((t, height, depth), wall, "wall_left")
    if window:
        left = left.subtract(Box((3 * t, height * 0.45, depth * 0.35)).translate(y=height * 0.08))
    return out.add(left.translate(-width / 2 - t / 2, height / 2))


def terrain(size: float = 10.0, height: float = 1.0, resolution: int = 48, seed: int = 0, material: M | None = None,
            name: str = AutoName("terrain")) -> Mesh:
    """Rolling hills from smooth noise, as a closed solid. Fixed; the lowest valley is at y = 0."""
    s, h = m3.number(size, "size", above=0), m3.number(height, "height", above=0)
    n = int(m3.number(resolution, "resolution", minimum=4, maximum=400)) + 1
    rng = np.random.default_rng(seed)
    x, z = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    y = np.zeros_like(x)
    for f in (1, 2, 3, 5):
        for _ in range(3):
            turn, phase = rng.uniform(0, 2 * np.pi, 2)
            y += np.sin(2 * np.pi * f * (x * np.cos(turn) + z * np.sin(turn)) + phase) / f ** 1.3
    y = (y - y.min()) / (y.max() - y.min()) * h
    base = -0.1 * h
    top = np.column_stack([(x.ravel() - 0.5) * s, y.ravel(), (z.ravel() - 0.5) * s])
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    up = np.vstack([np.column_stack([a, c, b]), np.column_stack([a, d, c])])
    rim = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
    r2, o = np.roll(rim, -1), n * n
    walls = np.vstack([np.column_stack([rim, r2, r2 + o]), np.column_stack([rim, r2 + o, rim + o])])
    verts = np.vstack([top, top * (1, 0, 1) + (0, base, 0)])
    solid = solid_from_arrays(verts, np.vstack([up, up[:, ::-1] + o, walls]), "terrain", "Use a lower resolution.")
    out = Mesh(Geometry.from_solid(solid, 60), material or M.noise(), name)
    out.kind = "terrain"
    return out.set_fixed()


def gear(teeth: int = 16, radius: float = 0.5, thickness: float = 0.15, bore: float = 0.12, material: M | None = None,
         name: str = AutoName("gear")) -> Mesh:
    """Spur gear lying flat. ``radius`` is the pitch radius; two gears mesh at the sum of their radii."""
    n = int(m3.number(teeth, "teeth", minimum=6, maximum=300))
    r = m3.number(radius, "radius", above=0)
    module = 2 * r / n
    outer, root = r + module, r - 1.25 * module
    if not 0 <= bore < root:
        raise InvalidParameterError("The bore does not fit inside the gear.", bore=bore, root_radius=root,
                                    suggestion=f"Use a bore below {root:.3g}.")
    pitch = 2 * np.pi / n
    pts = [(rad * np.cos((i + f) * pitch), rad * np.sin((i + f) * pitch))
           for i in range(n) for f, rad in ((-0.31, root), (-0.235, r), (-0.12, outer), (0.12, outer), (0.235, r), (0.31, root))]
    out = Extrude(pts, thickness, material=material or M.metal("steel"), name=name, holes=[circle(bore)] if bore > 0 else [])
    out.translate(y=thickness / 2)
    return out


def stairs(steps: int = 8, width: float = 1.0, rise: float = 0.17, run: float = 0.28, material: M | None = None,
           name: str = AutoName("stairs")) -> Mesh:
    """Solid staircase that climbs toward -Z."""
    n = int(m3.number(steps, "steps", minimum=1, maximum=200))
    for value, label in ((width, "width"), (rise, "rise"), (run, "run")):
        m3.number(value, label, above=0)
    first = Box((width, rise, run * n))
    parts = [Box((width, rise, run * (n - i))).translate(y=rise * i, z=-run * i / 2) for i in range(1, n)]
    solid: Mesh = first.union(*parts) if parts else first
    solid.material, solid.name, solid.kind = material or M.matte("#c9c4b8"), name, "stairs"
    return solid.translate(y=rise / 2)


def mug(radius: float = 0.042, height: float = 0.095, material: M | None = None, name: str = AutoName("mug")) -> Mesh:
    """Mug with a handle on its right (+X) side."""
    r, h = m3.number(radius, "radius", above=0.01), m3.number(height, "height", above=0.02)
    wall = 0.1 * r
    k = 0.3 * h
    loop = [(r * 0.96, k, 0), (r * 1.45, k * 0.95, 0), (r * 1.72, 0, 0), (r * 1.45, -k * 0.95, 0), (r * 0.96, -k, 0)]
    handle = Sweep(circle(0.11 * r, 16), loop)
    body = Cylinder(r, h).union(handle).subtract(Cylinder(r - wall, h).translate(y=1.6 * wall))
    body.material, body.name, body.kind = material or M.ceramic("#3b82f6"), name, "mug"
    return body.translate(y=h / 2)


__all__ = ["bookshelf", "chair", "gear", "grass", "lamp", "mug", "rock", "room", "stairs", "table", "terrain", "tree"]
