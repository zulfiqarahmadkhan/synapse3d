"""The feedback loop: a structured report of support, collisions, balance and framing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..core import math3d as m3
from ..core.math3d import Array
from ..core.node import SceneNode
from ..geometry.mesh import Mesh
from ..layout.collision import CONTACT_TOL, Part, drop_distance, parts_of, separation

if TYPE_CHECKING:
    from ..core.scene import Scene

GROUND_TOL = 1e-3  # up to 1 mm above a surface counts as resting on it
Severity = Literal["ERROR", "WARNING"]


class EntityReport(BaseModel):
    """Where one object is and how large it is."""

    name: str
    type: str
    parent: str | None = None
    position: list[float]
    rotation_deg: list[float]
    bounds_min: list[float]
    bounds_max: list[float]
    size: list[float]


class SupportReport(BaseModel):
    """What holds an object up."""

    name: str
    is_grounded: bool
    supported_by: list[str] = Field(default_factory=list)
    distance_to_floor: float | None = Field(None, description="Free fall in metres; null if nothing is below.")
    is_stable: bool = True


class CollisionReport(BaseModel):
    """Two objects that share volume."""

    pair: list[str]
    overlap_m: float
    severity: Severity
    move_first_by: list[float] = Field(description="Shift of the first object that ends the overlap.")


class FramingReport(BaseModel):
    """How an object appears to the active camera."""

    name: str
    status: Literal["visible", "clipped", "occluded", "out_of_view"]
    in_frame: float = Field(description="Share of the object's outline inside the picture, 0..1.")
    visible: float = Field(description="Share of sampled points not hidden by other objects, 0..1.")
    height_fraction: float = Field(description="Object height relative to the picture height.")


class Issue(BaseModel):
    """A problem and how to fix it."""

    code: str
    severity: Severity
    nodes: list[str]
    message: str
    suggestion: str
    time: float = 0.0


class SpatialReport(BaseModel):
    """Result of ``scene.inspect()``. ``print(report.summary())`` gives a compact text version."""

    time: float
    entities: list[EntityReport]
    support: list[SupportReport]
    collisions: list[CollisionReport]
    framing: list[FramingReport]
    issues: list[Issue]

    @property
    def errors(self) -> list[Issue]:
        """Issues with severity ERROR."""
        return [i for i in self.issues if i.severity == "ERROR"]

    @property
    def ok(self) -> bool:
        """True when there are no errors (warnings are allowed)."""
        return not self.errors

    def to_json(self) -> str:
        """Indented JSON."""
        return self.model_dump_json(indent=2)

    def summary(self) -> str:
        """Short text for a terminal or a prompt."""
        lines = [f"t={self.time:g}s: {len(self.entities)} objects, {len(self.errors)} errors, "
                 f"{len(self.issues) - len(self.errors)} warnings"]
        held = {s.name: s for s in self.support}
        for e in self.entities:
            s = held.get(e.name)
            base = "" if s is None else (f" on {', '.join(s.supported_by)}" if s.supported_by else
                                         " fixed" if s.is_grounded else " unsupported")
            lines.append(f"  {e.name} [{e.type}] at {e.position} size {e.size}{base}")
        lines += [f"  {i.severity} {i.code}: {i.message} Fix: {i.suggestion}" for i in self.issues]
        return "\n".join(lines)


class TimelineReport(BaseModel):
    """Result of ``scene.inspect_timeline()``: each distinct issue with the first time it was seen."""

    times: list[float]
    issues: list[Issue]

    @property
    def errors(self) -> list[Issue]:
        """Issues with severity ERROR."""
        return [i for i in self.issues if i.severity == "ERROR"]

    @property
    def ok(self) -> bool:
        """True when no sampled time has an error."""
        return not self.errors

    def summary(self) -> str:
        """Short text for a terminal or a prompt."""
        head = f"{len(self.times)} times checked, {len(self.errors)} errors, {len(self.issues) - len(self.errors)} warnings"
        return "\n".join([head, *(f"  t={i.time:g}s {i.severity} {i.code}: {i.message} Fix: {i.suggestion}"
                                  for i in self.issues)])


def _r(v: Any) -> list[float]:
    return [round(float(x), 4) + 0.0 for x in v]


def _entity(node: SceneNode) -> EntityReport:
    b = node.bounds
    return EntityReport(name=node.name, type=node.kind, parent=node.parent.name if node.parent else None,
                        position=_r(node.world_position), rotation_deg=_r(m3.quat_to_euler(node.world_quaternion)),
                        bounds_min=_r(b.min), bounds_max=_r(b.max), size=_r(b.size))


def _center_of_mass(parts: list[Part]) -> Array:
    total, moment = 0.0, np.zeros(3)
    for p in parts:
        mesh = p.solid.to_mesh64()
        tri = np.array(mesh.vert_properties[:, :3])[np.array(mesh.tri_verts, dtype=np.int64)]
        vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6
        total += float(vol.sum())
        moment += (vol[:, None] * tri.sum(axis=1) / 4).sum(axis=0)
    return moment / total


def _balanced(parts: list[Part], supports: list[list[Part]]) -> bool:
    """Is the centre of mass above the convex hull of the contact area?"""
    from scipy.spatial import ConvexHull, QhullError

    touch = []
    for p in parts:
        low = p.moved(np.array([0, -2 * GROUND_TOL, 0]))
        for group in supports:
            for q in group:
                if low.bounds.overlaps(q.bounds):
                    shared = low.solid ^ q.solid
                    if not shared.is_empty():
                        touch.append(np.array(shared.to_mesh64().vert_properties[:, [0, 2]]))
    if not touch:
        return True
    try:
        hull = ConvexHull(np.vstack(touch))
    except QhullError:
        return True
    com = _center_of_mass(parts)[[0, 2]]
    return bool(np.all(hull.equations[:, :2] @ com + hull.equations[:, 2] <= 2e-3))


def _support(objects: list[SceneNode], parts: dict[int, list[Part]]) -> list[SupportReport]:
    use_ground = not any(o.fixed for o in objects)
    out: dict[str, SupportReport] = {}
    for obj in objects:
        if obj.fixed:
            out[obj.name] = SupportReport(name=obj.name, is_grounded=True, distance_to_floor=0.0)
            continue
        others = [o for o in objects if o is not obj]
        mine = parts[id(obj)]
        landed = drop_distance(mine, [parts[id(o)] for o in others])
        bottom = float(obj.bounds.min[1])
        if landed is None:
            ground = bottom if use_ground and bottom >= -GROUND_TOL else None
            on = ["world_ground"] if ground is not None and ground <= GROUND_TOL else []
            out[obj.name] = SupportReport(name=obj.name, is_grounded=bool(on), supported_by=on, distance_to_floor=ground)
            continue
        dist, first = landed
        on, stable = [], True
        if dist <= GROUND_TOL:
            low = [p.moved(np.array([0, -2 * GROUND_TOL, 0])) for p in mine]
            held = [o for i, o in enumerate(others) if i == first or any(
                p.bounds.overlaps(q.bounds) and not (p.solid ^ q.solid).is_empty() for p in low for q in parts[id(o)])]
            held = [o for o in held if o.fixed or o.bounds.center[1] < obj.bounds.center[1]] or [others[first]]
            on = [o.name for o in held]
            stable = _balanced(mine, [parts[id(o)] for o in held])
        out[obj.name] = SupportReport(name=obj.name, is_grounded=bool(on), supported_by=on,
                                      distance_to_floor=round(dist, 6), is_stable=stable)
    # being held up only counts when the chain of supporters ends on something solid
    solid = {o.name for o in objects if o.fixed or o.allow_floating} | {"world_ground"}
    while True:
        more = {s.name for s in out.values() if s.name not in solid and solid & set(s.supported_by)}
        if not more:
            break
        solid |= more
    for s in out.values():
        if s.supported_by and s.name not in solid:
            s.is_grounded = False
    return list(out.values())


def _framing(scene: Scene, subjects: Sequence[SceneNode], objects: list[SceneNode],
             parts: dict[int, list[Part]]) -> list[FramingReport]:
    w, h = scene.resolution
    eye = scene.camera.world_position
    out = []
    for node in subjects:
        own = parts.get(id(node)) or parts_of(node)
        pts = np.vstack([p.hull for p in own])
        if len(pts) > 200:
            pts = pts[np.linspace(0, len(pts) - 1, 200).astype(int)]
        px, depth = scene.camera.project(pts, w, h)
        inside = (depth > 0.01) & (px[:, 0] >= 0) & (px[:, 0] <= w) & (px[:, 1] >= 0) & (px[:, 1] <= h)
        in_frame = float(inside.mean())
        center = np.asarray(node.center)
        cpx, cdepth = scene.camera.project(center[None], w, h)
        center_in = bool(cdepth[0] > 0.01 and 0 <= cpx[0, 0] <= w and 0 <= cpx[0, 1] <= h)
        probe = [center] if center_in else []
        probe += [center + (p - center) * 0.95 for p in pts[inside][:: max(1, int(inside.sum()) // 24)]]
        blockers = [q for o in objects if o is not node.assembly and _opaque(o) for q in parts[id(o)]]
        clear = [not any(q.solid.ray_cast(tuple(eye), tuple(p)) for q in blockers) for p in probe]
        visible = float(np.mean(clear)) if clear else 0.0
        front = depth > 0.01
        tall = float((px[front, 1].max() - px[front, 1].min()) / h) if front.any() else 0.0
        status: Literal["visible", "clipped", "occluded", "out_of_view"] = (
            "out_of_view" if in_frame == 0 and not center_in else "occluded" if visible < 0.15
            else "clipped" if in_frame < 0.98 else "visible")
        out.append(FramingReport(name=node.name, status=status, in_frame=round(in_frame, 3), visible=round(visible, 3),
                                 height_fraction=round(tall, 3)))
    return out


def _opaque(node: SceneNode) -> bool:
    return any(m.visible and m.material.opacity * m.opacity > 0.5 for m in node.meshes())


def inspect_scene(scene: Scene, time: float | None = None, subjects: Sequence[SceneNode] | None = None,
                  include_internal: bool = False) -> SpatialReport:
    """Build a :class:`SpatialReport`. The scene's current time is left as it was."""
    before = scene.time
    t = before if time is None else m3.number(time, "time", minimum=0)
    try:
        scene.evaluate(t)
        return _inspect(scene, t, subjects, include_internal)
    finally:
        scene.evaluate(before)


def _inspect(scene: Scene, t: float, subjects: Sequence[SceneNode] | None, internal: bool) -> SpatialReport:
    objects = [o for o in scene.objects if o.visible]
    parts = {id(o): parts_of(o) for o in objects}
    entities = [_entity(o) for o in objects]
    issues: list[Issue] = []

    def issue(code: str, severity: Severity, nodes: list[str], message: str, suggestion: str) -> None:
        issues.append(Issue(code=code, severity=severity, nodes=nodes, message=message, suggestion=suggestion, time=t))

    pairs: list[tuple[SceneNode, SceneNode, list[Part], list[Part]]] = [
        (a, b, parts[id(a)], parts[id(b)]) for i, a in enumerate(objects) for b in objects[i + 1:]
        if not (a.fixed and b.fixed) and a.bounds.overlaps(b.bounds)]
    if internal:
        for o in objects:
            meshes = [m for m in o.meshes() if m is not o]
            entities += [_entity(m) for m in meshes]
            own = {id(m): _single(m) for m in o.meshes()}
            ms: list[Mesh] = list(o.meshes())
            pairs += [(a, b, own[id(a)], own[id(b)]) for i, a in enumerate(ms) for b in ms[i + 1:]
                      if a.bounds.overlaps(b.bounds)]
    collisions = []
    for a, b, pa, pb in pairs:
        # report the shift of whichever object is free to move, listed first
        if a.fixed:
            a, b, pa, pb = b, a, pb, pa
        free = separation(pa, pb)
        if free is None or free[0] <= CONTACT_TOL:
            continue
        severity: Severity = "ERROR" if free[0] > 1e-3 else "WARNING"
        shift = _r(free[1] * free[0])
        collisions.append(CollisionReport(pair=[a.name, b.name], overlap_m=round(free[0], 5), severity=severity,
                                          move_first_by=shift))
        issue("COLLISION", severity, [a.name, b.name], f"'{a.name}' and '{b.name}' overlap by {free[0]:.4g} m.",
              f"Move '{a.name}' by {shift} m, use place_on/place_next_to, or call scene.resolve_collisions().")

    support = _support(objects, parts)
    by_name = {o.name: o for o in objects}
    for s in support:
        node = by_name[s.name]
        if node.allow_floating:
            continue
        if not s.is_grounded and not s.supported_by:
            if s.distance_to_floor is None:
                issue("NO_FLOOR", "ERROR", [s.name], f"'{s.name}' has nothing underneath.",
                      f"Place it with place_on(...), or call set_floating() if '{s.name}' should hang in the air.")
            else:
                issue("FLOATING", "ERROR", [s.name], f"'{s.name}' floats {s.distance_to_floor:.4g} m above the surface below.",
                      f"Lower it by {s.distance_to_floor:.4g} m, use place_on(...), or call set_floating().")
        elif not s.is_grounded:
            issue("FLOATING_SUPPORT", "ERROR", [s.name, *s.supported_by],
                  f"'{s.name}' rests on {s.supported_by}, which is itself unsupported.", "Fix the lowest object first.")
        elif not s.is_stable:
            issue("UNSTABLE", "WARNING", [s.name], f"'{s.name}' would tip over: its centre of mass is outside its support.",
                  "Move it further onto the surface or widen its base.")

    if subjects is None:
        subjects = [o for o in objects if not o.fixed]
    framing = _framing(scene, subjects, objects, parts)
    for f in framing:
        if f.status == "out_of_view":
            issue("OUT_OF_VIEW", "WARNING", [f.name], f"The camera does not see '{f.name}'.",
                  "Aim with scene.camera.look_at(obj) or fit it with scene.camera.frame(obj).")
        elif f.status == "clipped":
            issue("CLIPPED", "WARNING", [f.name], f"Only {f.in_frame:.0%} of '{f.name}' is inside the picture.",
                  "Move the camera back or use scene.camera.frame(obj).")
        elif f.status == "occluded":
            issue("OCCLUDED", "WARNING", [f.name], f"'{f.name}' is hidden behind other objects.", "Move the camera or the object.")
    pending = [(n, a) for n in scene.nodes for a in n._pending]
    if pending:
        names = sorted({n.name for n, _ in pending})
        issue("UNSCHEDULED_ACTION", "WARNING", names,
              f"{len(pending)} animation action(s) were created but never scheduled, so nothing will move.",
              "Pass them to scene.play(...), scene.parallel([...]) or scene.sequence([...]).")
    if not scene.lights and str(scene.environment) == "none":
        issue("NO_LIGHT", "WARNING", [], "The scene has no light.", "Call scene.add_studio_lighting().")
    return SpatialReport(time=t, entities=entities, support=support, collisions=collisions, framing=framing, issues=issues)


def _single(mesh: Mesh) -> list[Part]:
    hull = m3.transform_points(mesh.world_matrix, mesh.geometry.solid_hull_vertices)
    from ..core.node import Bounds

    return [Part(mesh.name, mesh.world_solid, hull, mesh.geometry.convex, Bounds(hull.min(axis=0), hull.max(axis=0)))]


def inspect_timeline(scene: Scene, samples: int = 12) -> TimelineReport:
    """Inspect at evenly spaced times and at every clip end.

    An object that is being moved by an action may be in the air, so support is only judged at rest.
    """
    n = int(m3.number(samples, "samples", minimum=1, maximum=10000))
    ends = [c.start + c.duration for c in scene.timeline.clips]
    times = sorted({round(float(t), 6) for t in [*np.linspace(0, scene.duration, n), *ends]})
    seen: dict[tuple[str, tuple[str, ...]], Issue] = {}
    for t in times:
        starting, ending, moving = set(), set(), set()
        for c in scene.timeline.clips:
            name, end = c.node.assembly.name, c.start + c.duration
            if c.start + 1e-6 < t < end - 1e-6:
                moving.add(name)
            elif abs(c.start - t) <= 1e-6:
                starting.add(name)
            elif abs(end - t) <= 1e-6:
                ending.add(name)
        moving |= starting & ending  # handover between two moves, e.g. the top of a hop
        for issue in inspect_scene(scene, t).issues:
            if issue.code in ("FLOATING", "FLOATING_SUPPORT", "NO_FLOOR", "UNSTABLE") and moving & set(issue.nodes):
                continue
            key = (issue.code, tuple(issue.nodes))
            if key not in seen or (issue.severity == "ERROR" and seen[key].severity != "ERROR"):
                seen[key] = issue
    return TimelineReport(times=times, issues=sorted(seen.values(), key=lambda i: (i.severity != "ERROR", i.time)))
