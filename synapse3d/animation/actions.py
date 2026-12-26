"""Composable animation actions.

An action describes a change. Nothing happens until it is scheduled with ``scene.play``, ``scene.parallel``,
``scene.sequence`` or ``scene.stagger``. Start values are read at the moment the action begins.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core import math3d as m3
from ..core.errors import InvalidParameterError
from ..core.math3d import Array, CatmullRom, VecLike
from ..core.node import OPPOSITE, Anchor, SceneNode
from ..layout.constraints import target_point
from ..materials.pbr import parse_color
from .easing import Ease, EaseFn, resolve_ease, spring_curve
from .timeline import Clip, Timeline

if TYPE_CHECKING:
    from ..geometry.mesh import Mesh

Sampler = Callable[[float], Any]


class Action:
    """Base class: something with a duration that can be placed on a timeline."""

    bound = False

    def __init__(self, duration: float) -> None:
        self.duration = m3.number(duration, "duration", minimum=0)

    def bind(self, start: float, timeline: Timeline) -> float:
        """Add clips to the timeline and return the end time."""
        self.bound = True
        return start + self.duration

    def then(self, *actions: Action) -> Sequence_:
        """Follow this action with others."""
        return Sequence_([self, *actions])

    def after(self, delay: float) -> Sequence_:
        """Start this action ``delay`` seconds later."""
        return Sequence_([Wait(delay), self])


class Wait(Action):
    """Do nothing for a while."""


class Sequence_(Action):
    """Actions one after another."""

    def __init__(self, actions: Sequence[Action]) -> None:
        self.actions = _check(actions)
        super().__init__(sum(a.duration for a in self.actions))

    def bind(self, start: float, timeline: Timeline) -> float:
        """Bind each action where the previous one ends."""
        self.bound = True
        for action in self.actions:
            start = action.bind(start, timeline)
        return start


class Parallel(Action):
    """Actions that start together."""

    def __init__(self, actions: Sequence[Action]) -> None:
        self.actions = _check(actions)
        super().__init__(max((a.duration for a in self.actions), default=0))

    def bind(self, start: float, timeline: Timeline) -> float:
        """Bind all actions at ``start``."""
        self.bound = True
        return max([a.bind(start, timeline) for a in self.actions], default=start)


class Stagger(Action):
    """Actions that start a fixed delay apart."""

    def __init__(self, actions: Sequence[Action], delay: float = 0.1) -> None:
        self.actions, self.delay = _check(actions), m3.number(delay, "delay", minimum=0)
        super().__init__(max((i * self.delay + a.duration for i, a in enumerate(self.actions)), default=0))

    def bind(self, start: float, timeline: Timeline) -> float:
        """Bind action ``i`` at ``start + i * delay``."""
        self.bound = True
        return max([a.bind(start + i * self.delay, timeline) for i, a in enumerate(self.actions)], default=start)


def _check(actions: Any) -> list[Action]:
    out = [actions] if isinstance(actions, Action) else list(actions) if isinstance(actions, Iterable) else [actions]
    for a in out:
        if not isinstance(a, Action):
            raise InvalidParameterError(f"Expected an animation action, got {type(a).__name__}.",
                                        suggestion="Create actions with obj.animate, e.g. obj.animate.move_to(...).")
    return out


class NodeAction(Action):
    """Action on one node. ``build`` runs with the scene posed at the start time and returns the channels."""

    def __init__(self, node: SceneNode, duration: float, label: str, build: Callable[[], dict[str, Sampler]],
                 late: bool = False) -> None:
        super().__init__(duration)
        self.node, self.label, self.build, self.late = node, label, build, late
        node._pending.append(self)

    def bind(self, start: float, timeline: Timeline) -> float:
        """Read the start state and add one clip per channel."""
        if self.bound:
            raise InvalidParameterError(f"'{self.label}' on '{self.node.name}' was already scheduled.",
                                        suggestion="Create a new action for each use.")
        timeline.evaluate(start)
        for channel, sample in self.build().items():
            timeline.add_clip(Clip(self.node, channel, start, self.duration, sample, self.label, self.late))
        self.bound = True
        return start + self.duration


def goal_position(node: SceneNode, target: SceneNode | VecLike) -> Array:
    """World position of the node's origin once it has reached ``target``.

    A plain point receives the origin. An anchor such as ``table.top_center`` receives the matching opposite
    face, so the object ends up resting on the table. A node with geometry means its ``top_center``.
    """
    if isinstance(target, SceneNode):
        target = target.top_center if any(True for _ in target.meshes()) else target.world_position
    if isinstance(target, Anchor) and target.side is not None:
        own = node.center if target.side == "center" else node.anchor(OPPOSITE[target.side])
        return node.world_position + np.asarray(target) - np.asarray(own)
    return m3.vec(target, 3, "target")


class Animator:
    """Factory for actions on one node, reached through ``obj.animate``."""

    def __init__(self, node: SceneNode) -> None:
        self.node = node

    def _timed(self, duration: float, ease: EaseFn | str) -> tuple[float, Callable[[float], float]]:
        d, fn = m3.number(duration, "duration", minimum=0), resolve_ease(ease)
        return d, (lambda tau: fn(tau / d)) if d > 0 else (lambda tau: 1.0)

    def _move(self, duration: float, label: str, path: Callable[[], Callable[[float], Array]]) -> NodeAction:
        """Position action from a world-space path; the parent is taken as it is at the start."""
        def build() -> dict[str, Sampler]:
            world = path()
            inverse = np.linalg.inv(self.node._parent_matrix())
            return {"position": lambda tau: inverse[:3, :3] @ world(tau) + inverse[:3, 3]}
        return NodeAction(self.node, duration, label, build)

    def move_to(self, target: SceneNode | VecLike, duration: float = 1.0, ease: EaseFn | str = Ease.CUBIC_IN_OUT,
                arc: float = 0.0) -> NodeAction:
        """Move to a point, an anchor (``table.top_center`` rests on the table) or on top of a node.

        ``arc`` lifts the middle of the path by that many metres, for hops and pick-and-place moves.
        """
        d, u = self._timed(duration, ease)
        lift = m3.number(arc, "arc")

        def path() -> Callable[[float], Array]:
            a = self.node.world_position
            b = goal_position(self.node, target)
            return lambda tau: a + (b - a) * u(tau) + np.array([0, lift * 4 * u(tau) * (1 - u(tau)), 0])
        return self._move(d, "move_to", path)

    def move_by(self, delta: VecLike, duration: float = 1.0, ease: EaseFn | str = Ease.CUBIC_IN_OUT) -> NodeAction:
        """Move by a world-space offset."""
        d, u = self._timed(duration, ease)
        step = m3.vec(delta, 3, "delta")

        def path() -> Callable[[float], Array]:
            a = self.node.world_position
            return lambda tau: a + step * u(tau)
        return self._move(d, "move_by", path)

    def spring_to(self, target: SceneNode | VecLike, stiffness: float = 120.0, damping: float = 14.0,
                  mass: float = 1.0, duration: float | None = None) -> NodeAction:
        """Move like a mass on a damped spring. The duration defaults to the time it takes to settle."""
        x, settle = spring_curve(stiffness, damping, mass)
        d = settle if duration is None else m3.number(duration, "duration", above=0)
        rest = 1 - x(d)

        def path() -> Callable[[float], Array]:
            a = self.node.world_position
            b = goal_position(self.node, target)
            return lambda tau: b.copy() if tau >= d else a + (b - a) * (x(tau) + rest * tau / d)
        return self._move(d, "spring_to", path)

    def follow_path(self, points: Sequence[VecLike], duration: float = 3.0, orient_to_path: bool = False,
                    ease: EaseFn | str = Ease.SMOOTH, closed: bool = False) -> NodeAction:
        """Travel along a smooth curve through ``points``, starting from the current position."""
        d, u = self._timed(duration, ease)
        CatmullRom(points, closed)  # validate now, not when scheduled

        def build() -> dict[str, Sampler]:
            pts = [m3.vec(p, 3, "point") for p in points]
            here = self.node.world_position
            if np.linalg.norm(pts[0] - here) > 1e-6 and not closed:
                pts.insert(0, here)
            curve = CatmullRom(pts, closed)
            matrix = self.node._parent_matrix()
            inverse, q_parent = np.linalg.inv(matrix), m3.quat_inv(m3.decompose(matrix)[1])
            out: dict[str, Sampler] = {"position": lambda tau: inverse[:3, :3] @ curve.point(u(tau)) + inverse[:3, 3]}
            if orient_to_path:
                sign = self.node.forward_sign
                out["rotation"] = lambda tau: m3.quat_mul(q_parent, m3.quat_look(curve.tangent(u(tau)), forward_sign=sign))
            return out
        return NodeAction(self.node, d, "follow_path", build)

    def orbit(self, center: SceneNode | VecLike, axis: str | VecLike = "y", angle: float = 360.0,
              duration: float = 4.0, ease: EaseFn | str = Ease.SMOOTH, turn: bool | None = None) -> NodeAction:
        """Circle around a point. ``turn`` keeps the same side toward the centre (default: cameras only)."""
        d, u = self._timed(duration, ease)
        ax = {"x": np.eye(3)[0], "y": np.eye(3)[1], "z": np.eye(3)[2]}.get(axis) if isinstance(axis, str) else m3.vec(axis)
        if ax is None:
            raise InvalidParameterError(f"Unknown axis '{axis}'.", suggestion="Use 'x', 'y', 'z' or a vector.")
        total = m3.number(angle, "angle")
        turning = self.node.forward_sign < 0 if turn is None else turn

        def build() -> dict[str, Sampler]:
            c = target_point(center)
            arm, q0 = self.node.world_position - c, self.node.world_quaternion
            matrix = self.node._parent_matrix()
            inverse, q_parent = np.linalg.inv(matrix), m3.quat_inv(m3.decompose(matrix)[1])

            def spin(tau: float) -> Array:
                return m3.quat_axis_angle(ax, total * u(tau))
            out: dict[str, Sampler] = {
                "position": lambda tau: inverse[:3, :3] @ (c + m3.quat_rotate(spin(tau), arm)) + inverse[:3, 3]}
            if turning:
                out["rotation"] = lambda tau: m3.quat_mul(q_parent, m3.quat_mul(spin(tau), q0))
            return out
        return NodeAction(self.node, d, "orbit", build)

    def rotate_by(self, angles: VecLike, duration: float = 1.0, ease: EaseFn | str = Ease.CUBIC_IN_OUT) -> NodeAction:
        """Turn by degrees about the node's own axes. Full turns such as ``(0, 720, 0)`` work."""
        d, u = self._timed(duration, ease)
        step = m3.vec(angles, 3, "angles")

        def build() -> dict[str, Sampler]:
            q0 = self.node.quaternion
            return {"rotation": lambda tau: m3.quat_mul(q0, m3.quat_from_euler(step * u(tau)))}
        return NodeAction(self.node, d, "rotate_by", build)

    def rotate_to(self, angles: VecLike, duration: float = 1.0, ease: EaseFn | str = Ease.CUBIC_IN_OUT) -> NodeAction:
        """Turn to Euler angles (relative to the parent) along the shortest arc."""
        d, u = self._timed(duration, ease)
        goal = m3.quat_from_euler(m3.vec(angles, 3, "angles"))

        def build() -> dict[str, Sampler]:
            q0 = self.node.quaternion
            return {"rotation": lambda tau: m3.quat_slerp(q0, goal, u(tau))}
        return NodeAction(self.node, d, "rotate_to", build)

    def look_at(self, target: SceneNode | VecLike, duration: float = 1.0,
                ease: EaseFn | str = Ease.CUBIC_IN_OUT) -> NodeAction:
        """Turn toward a target and keep aiming at it until the next rotation action.

        A node is tracked while it moves; a point or anchor stays where it was when the action was created.
        """
        d, u = self._timed(duration, ease)
        fixed = None if isinstance(target, SceneNode) else m3.vec(target, 3, "target")

        def build() -> dict[str, Sampler]:
            q0 = self.node.quaternion

            def sample(tau: float) -> Array:
                aim = target_point(target) if fixed is None else fixed
                direction = m3.normalize(aim - self.node.world_position, self.node.forward)
                q_parent = m3.decompose(self.node._parent_matrix())[1]
                goal = m3.quat_mul(m3.quat_inv(q_parent), m3.quat_look(direction, forward_sign=self.node.forward_sign))
                return m3.quat_slerp(q0, goal, u(tau))
            return {"rotation": sample}
        return NodeAction(self.node, d, "look_at", build, late=True)

    def scale_to(self, scale: float | VecLike, duration: float = 1.0,
                 ease: EaseFn | str = Ease.CUBIC_IN_OUT) -> NodeAction:
        """Change the scale."""
        d, u = self._timed(duration, ease)
        goal = m3.vec([scale] * 3 if np.isscalar(scale) else scale, 3, "scale")
        if np.any(goal <= 0):
            raise InvalidParameterError("Scale factors must be positive.", scale=goal,
                                        suggestion="Use a small value such as 0.001, or fade_to(0), to hide an object.")

        def build() -> dict[str, Sampler]:
            a = self.node.scale
            return {"scale": lambda tau: np.maximum(1e-6, a + (goal - a) * u(tau))}
        return NodeAction(self.node, d, "scale_to", build)

    def fade_to(self, opacity: float, duration: float = 1.0, ease: EaseFn | str = Ease.SMOOTH) -> NodeAction:
        """Change the opacity of the node and everything in it."""
        d, u = self._timed(duration, ease)
        goal = m3.number(opacity, "opacity", minimum=0, maximum=1)

        def build() -> dict[str, Sampler]:
            a = self.node.opacity
            return {"opacity": lambda tau: min(1.0, max(0.0, a + (goal - a) * u(tau)))}
        return NodeAction(self.node, d, "fade_to", build)

    def color_to(self, color: Any, duration: float = 1.0, ease: EaseFn | str = Ease.SMOOTH) -> NodeAction:
        """Change a mesh's colour."""
        mesh, d, e = self._mesh("color_to"), m3.number(duration, "duration", above=0), resolve_ease(ease)
        goal = np.array(parse_color(color))

        def build() -> dict[str, Sampler]:
            m = mesh.material
            if m.texture is not None:
                m = m.with_(texture=None)
            start = np.array(m.base_color)
            return {"material": lambda tau: m.with_(base_color=tuple(np.clip(start + (goal - start) * e(tau / d), 0, 1)))}
        return NodeAction(mesh, d, "color_to", build)

    def zoom_to(self, fov: float, duration: float = 1.0, ease: EaseFn | str = Ease.SMOOTH) -> NodeAction:
        """Change a camera's field of view; smaller zooms in."""
        if self.node.kind != "camera":
            raise InvalidParameterError("Only a camera can zoom.", suggestion="Use scene.camera.animate.zoom_to(25).")
        goal, d, e = m3.number(fov, "fov", minimum=1, maximum=170), m3.number(duration, "duration", above=0), resolve_ease(ease)

        def build() -> dict[str, Sampler]:
            start = float(self.node._get("fov"))
            return {"fov": lambda tau: start + (goal - start) * e(tau / d)}
        return NodeAction(self.node, d, "zoom_to", build)

    def _mesh(self, verb: str) -> Mesh:
        from ..geometry.mesh import Mesh

        if not isinstance(self.node, Mesh):
            raise InvalidParameterError(f"{verb} works on a single mesh, not on '{self.node.name}'.",
                                        suggestion="Call it on one mesh of the group.")
        return self.node

    def deform(self, f: Callable[[Array, float], Array], duration: float = 1.0) -> NodeAction:
        """Reshape continuously: ``f(points, seconds) -> points`` gets the shape at the start, in local space."""
        mesh = self._mesh("deform")

        def build() -> dict[str, Sampler]:
            g = mesh.geometry
            return {"geometry": lambda tau: g.deformed(f(g.positions.copy(), tau))}
        return NodeAction(mesh, m3.number(duration, "duration", above=0), "deform", build)

    def morph_to(self, target: Mesh, duration: float = 1.0, ease: EaseFn | str = Ease.SMOOTH) -> NodeAction:
        """Flow into the shape and colour of another mesh, which does not need to be in the scene."""
        from .shapes import morph

        mesh, d, e = self._mesh("morph_to"), m3.number(duration, "duration", above=0), resolve_ease(ease)
        return NodeAction(mesh, d, "morph_to", lambda: morph(mesh, target, d, e))

    def reveal(self, duration: float = 1.0, axis: str = "x", ease: EaseFn | str = Ease.CUBIC_IN_OUT) -> NodeAction:
        """Draw the mesh on. A curve grows along its length; anything else is uncovered along ``axis``."""
        from .shapes import reveal

        mesh, d, e = self._mesh("reveal"), m3.number(duration, "duration", above=0), resolve_ease(ease)
        return NodeAction(mesh, d, "reveal", lambda: reveal(mesh, axis, d, e))

    def keyframes(self, keys: Mapping[float, Any], channel: str = "position",
                  ease: EaseFn | str = Ease.SMOOTH) -> NodeAction:
        """Hit explicit local values at given seconds after the start, e.g. ``{0: (0, 0, 0), 1: (1, 0, 0)}``."""
        track = KeyframeTrack(keys, channel, ease)
        return NodeAction(self.node, track.duration, "keyframes", lambda: {channel: track.sample})


class KeyframeTrack:
    """Interpolated keyframes for ``position``, ``rotation`` (degrees), ``scale`` or ``opacity``."""

    def __init__(self, keys: Mapping[float, Any], channel: str = "position", ease: EaseFn | str = Ease.SMOOTH) -> None:
        if channel not in ("position", "rotation", "scale", "opacity"):
            raise InvalidParameterError(f"Unknown channel '{channel}'.",
                                        suggestion="Use 'position', 'rotation', 'scale' or 'opacity'.")
        if not keys:
            raise InvalidParameterError("keyframes needs at least one key.", suggestion="e.g. {0: (0, 0, 0)}.")
        self.times = sorted(m3.number(t, "key time", minimum=0) for t in keys)
        values = [keys[t] for t in sorted(keys)]
        self.channel, self.ease = channel, resolve_ease(ease)
        self.values: list[Any] = [
            m3.number(v, "opacity", minimum=0, maximum=1) if channel == "opacity"
            else m3.quat_from_euler(m3.vec(v, 3, channel)) if channel == "rotation"
            else m3.vec([v] * 3 if channel == "scale" and np.isscalar(v) else v, 3, channel) for v in values]
        self.duration = self.times[-1]

    def sample(self, tau: float) -> Any:
        """Value at ``tau`` seconds."""
        i = int(np.searchsorted(self.times, tau, side="right")) - 1
        if i < 0:
            return self.values[0]
        if i >= len(self.times) - 1:
            return self.values[-1]
        u = self.ease((tau - self.times[i]) / (self.times[i + 1] - self.times[i]))
        a, b = self.values[i], self.values[i + 1]
        return m3.quat_slerp(a, b, u) if self.channel == "rotation" else a + (b - a) * u
