"""What all characters share: feelings, steps, looking and small gestures as timeline actions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Self

import numpy as np

from ..animation.actions import NodeAction, Sampler
from ..animation.easing import resolve_ease
from ..core import math3d as m3
from ..core.errors import InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import AutoName, Group, SceneNode
from ..geometry.builders import Sweep, circle
from ..geometry.mesh import Mesh
from ..geometry.primitives import Capsule, Sphere
from ..materials.pbr import PBRMaterial as M

#: mood (-1 sad .. 1 happy), closed laughing eyes, round surprised mouth
MOODS: dict[str, tuple[float, float, float]] = {
    "neutral": (0.2, 0, 0), "happy": (0.8, 0, 0), "joy": (1.0, 1, 0), "sad": (-0.9, 0, 0), "worried": (-0.5, 0, 0), "surprised": (0.3, 0, 1)}

BLACK = M(base_color="#14100f", roughness=0.08)
WHITE = M(base_color="black", emissive="#ffffff", roughness=1.0)


def fur(color: Any, rough: float = 0.75) -> M:
    """Soft matte material."""
    return M(base_color=color, roughness=rough)


def blob(radii: float | tuple[float, float, float], material: Any, at: VecLike = (0, 0, 0), segments: int = 40) -> Mesh:
    """Stretched ball."""
    out = Sphere(1.0, material if isinstance(material, M) else fur(material), segments=segments)
    out.scale = radii if isinstance(radii, tuple) else (radii,) * 3
    out.position = at
    return out


def part(name: str, at: VecLike = (0, 0, 0), *children: SceneNode) -> Group:
    """Group that pivots about ``at``."""
    out = Group(AutoName(name))
    out.position = at
    return out.add(*children)


def turn(node: SceneNode, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
    """Set the rotation: yaw (y), then pitch (x), then roll (z)."""
    q = m3.quat_mul(m3.quat_axis_angle((1, 0, 0), x), m3.quat_axis_angle((0, 0, 1), z))
    node.quaternion = m3.quat_mul(m3.quat_axis_angle((0, 1, 0), y), q)


def arc(width: float, height: float, radius: float, material: M) -> Mesh:
    """Thin curved line, for mouths and closed eyes. A positive ``height`` lifts the ends."""
    return Sweep(circle(radius, 10), [(float(a * width), float(height * a * a), 0.0) for a in np.linspace(-1, 1, 9)], material)


class Face:
    """Eyes, brows and an optional mouth on a head group. :meth:`set` changes the expression."""

    def __init__(self, head: Group, eye_at: VecLike, eye: float, mouth_at: VecLike | None, mouth: float, brow_color: Any) -> None:
        self.eyes: list[Group] = []
        self.laughing: list[Group] = []
        self.brows: list[Group] = []
        k, e = eye, m3.vec(eye_at, 3, "eye_at")
        yaw = float(np.degrees(np.arctan2(e[0], e[2]))) * 0.8
        for side in (-1, 1):
            p = e * (side, 1, 1)
            ball = part("eye", p, blob((k, k * 1.2, k * .6), BLACK), blob(k * .34, WHITE, (k * .32, k * .48, k * .5), 16),
                        blob(k * .16, WHITE, (-k * .3, -k * .35, k * .52), 12))
            closed = part("laugh", p + (0, 0, k * .35), arc(k * 1.1, -k * .9, k * .2, BLACK))
            brow = part("brow", p + (0, k * 2.0, -k * .1), Capsule(k * .2, k * 1.7, fur(brow_color)).rotate(z=90))
            turn(ball, y=yaw * side)
            turn(closed, y=yaw * side)
            head.add(ball, closed, brow)
            self.eyes.append(ball)
            self.laughing.append(closed)
            self.brows.append(brow)
        self.brow_height, self.k = float(e[1]) + k * 2.0, k
        self.mouths: list[Group] = []
        if mouth_at is not None:
            w = mouth
            self.mouths = [part("smile", mouth_at, arc(w, w * .55, w * .13, BLACK)), part("frown", mouth_at, arc(w * .8, -w * .45, w * .13, BLACK)),
                           part("open", mouth_at, blob((w * .45, w * .55, w * .2), BLACK))]
            head.add(*self.mouths)

    def set(self, mood: float = 0.0, blink: float = 0.0, joy: bool = False, wow: bool = False, talk: float = 0.0) -> None:
        """Show an expression. ``talk`` opens the mouth from 0 to 1."""
        for side, ball, closed, brow in zip((-1, 1), self.eyes, self.laughing, self.brows, strict=True):
            ball.visible, closed.visible = not joy, joy
            big = 1.18 if wow else 1.0
            ball.scale = (big, max(.08, (1 - blink) * big * (1 + .08 * min(0.0, mood))), big)
            turn(brow, y=20 * side, z=(-22 if mood < 0 else -6) * abs(mood) * side)
            p = brow.position
            brow.position = (p[0], self.brow_height + self.k * (.5 if wow else .15 * mood), p[2])
        if self.mouths:
            smile, frown, opened = self.mouths
            speaking = wow or talk > 0.15
            opened.visible, smile.visible, frown.visible = speaking, not speaking and mood > -.15, not speaking and mood <= -.15
            opened.scale = (1.0, 1.0 if wow else 0.35 + 0.75 * min(talk, 1.0), 1.0)


class Character(Group):
    """Base class. Feet stand at y = 0 and the front is +Z. The character breathes and blinks by itself.

    ``walk_to``, ``look_toward``, ``feel``, ``wave``, ``jump``, ``nod``, ``talk`` and ``turn_to`` return actions for
    ``scene.play`` and ``scene.parallel``. Gestures, feelings, looking and walking can run at the same time.
    """

    kind = "character"
    step_length = 0.7  # metres walked in one full cycle at size 1
    pace = 1.0  # comfortable speed in m/s at size 1

    def __init__(self, name: str | None, size: float) -> None:
        super().__init__(name or AutoName(type(self).__name__.lower()))
        self.size_factor = m3.number(size, "size", above=0)
        self._base |= {"go": 0.0, "walked": 0.0, "mood": np.array(MOODS["neutral"]), "look": np.zeros(2), "wave": 0.0, "hop": 0.0,
                       "nod": np.zeros(2), "talk": 0.0}
        self.body = part("body")
        self.scale = self.size_factor
        self.add(self.body)
        self.head: Group = part("head")
        self.eye_height = 0.7

    def _start(self) -> None:
        for node in self.walk():
            if node is not self:
                node.set_floating()
        self.add_updater(lambda _, t: self._pose(t))

    def furry(self, length: float = 0.022, density: float = 70_000, seed: int = 0) -> Self:
        """Grow real fur (feathers on the duck) on the soft parts. Best in realistic renders; call it after placing the character."""
        soft = [m for m in self.meshes() if m.material.roughness == 0.75 and m.kind in ("sphere", "capsule", "cone")]
        apart: list[SceneNode] = [m for m in self.head.meshes() if m.material.roughness != 0.75]
        for i, m in enumerate(soft):
            if float(np.max(m.size)) > 0.09 * self.size_factor:
                m.grow_fur(length * self.size_factor, density / self.size_factor ** 2, seed=seed + i, avoid=apart)
        return self

    # --- reading the state -------------------------------------------------------------------------------

    def _pose(self, t: float) -> None:
        raise NotImplementedError

    def _phase(self) -> float:
        return float(self._get("walked")) / (self.step_length * self.size_factor) * 2 * np.pi

    def _blink(self, t: float) -> float:
        offset = sum(map(ord, self.name)) * 0.137
        return 1.0 if (t * .33 + offset) % 1 < .04 else 0.0

    def _express(self, face: Face, t: float) -> None:
        mood, joy, wow = self._get("mood")
        face.set(float(mood), self._blink(t), joy > .5, wow > .5, float(self._get("talk")))

    # --- actions -----------------------------------------------------------------------------------------

    def _channel(self, label: str, duration: float, name: str, f: Callable[[Any, float], Any]) -> NodeAction:
        d = m3.number(duration, "duration", above=0)

        def build() -> dict[str, Sampler]:
            start = self._get(name)
            return {name: lambda tau: f(start, tau / d)}
        return NodeAction(self, d, label, build)

    def walk_to(self, target: SceneNode | VecLike, duration: float | None = None, stop: float = 0.0) -> NodeAction:
        """Turn toward a floor position and step there, staying at the same height. ``stop`` leaves a gap in metres."""
        goal = np.asarray(target.world_position if isinstance(target, SceneNode) else m3.vec(target, 3, "target"), dtype=float)
        here = np.asarray(self.world_position)
        gap = max(0.0, float(np.hypot(*(goal - here)[[0, 2]])) - stop)
        d = m3.number(duration, "duration", above=0) if duration is not None else max(0.5, gap / (self.pace * self.size_factor) + 0.3)

        def build() -> dict[str, Sampler]:
            p, q = self.world_position, self.world_quaternion
            way = (goal - p) * (1, 0, 1)
            length = float(np.linalg.norm(way))
            travel = max(0.0, length - stop)
            if length < 1e-6 or travel == 0:
                return {"go": lambda tau: 0.0}
            direction = way / length
            to_parent = np.linalg.inv(self._parent_matrix())
            back = m3.quat_inv(m3.decompose(self._parent_matrix())[1])
            face = m3.quat_look(direction)
            soft = min(0.35, d / 4)
            before = float(self._get("walked"))

            def along(tau: float) -> float:  # constant speed with a soft start and stop
                x = min(tau, soft) ** 2 / 2 / soft + max(0.0, min(tau, d - soft) - soft)
                x += 0 if tau <= d - soft else soft / 2 - (d - tau) ** 2 / 2 / soft
                return x / (d - soft)

            def place(tau: float) -> Array:
                return m3.transform_points(to_parent, (p + direction * travel * along(tau))[None])[0]
            return {"position": place, "rotation": lambda tau: m3.quat_mul(back, m3.quat_slerp(q, face, min(1.0, tau / soft))),
                    "go": lambda tau: min(1.0, tau / soft, max(0.0, d - tau) / soft), "walked": lambda tau: before + travel * along(tau)}
        return NodeAction(self, d, "walk_to", build)

    def turn_to(self, target: SceneNode | VecLike, duration: float = 0.5) -> NodeAction:
        """Turn the whole body toward something."""
        def build() -> dict[str, Sampler]:
            goal = np.asarray(target.world_position if isinstance(target, SceneNode) else m3.vec(target, 3, "target"), dtype=float)
            way = (goal - self.world_position) * (1, 0, 1)
            if np.linalg.norm(way) < 1e-6:
                raise InvalidParameterError("The target is at the character's own place.", suggestion="Choose another point.")
            q0, back = self.quaternion, m3.quat_inv(m3.decompose(self._parent_matrix())[1])
            q1, ease = m3.quat_mul(back, m3.quat_look(way)), resolve_ease("smooth")
            return {"rotation": lambda tau: m3.quat_slerp(q0, q1, ease(tau / duration))}
        return NodeAction(self, m3.number(duration, "duration", above=0), "turn_to", build)

    def look_toward(self, target: SceneNode | VecLike | None, duration: float = 0.4) -> NodeAction:
        """Turn only the head toward something (``None``: straight ahead). The neck stops at 70 degrees."""
        def build() -> dict[str, Sampler]:
            start, goal = self._get("look"), np.zeros(2)
            if target is not None:
                point = np.asarray(target.center if isinstance(target, SceneNode) else m3.vec(target, 3, "target"), dtype=float)
                local = m3.transform_points(np.linalg.inv(self.world_matrix), point[None])[0] - (0, self.eye_height, 0)
                goal = np.clip(np.degrees([np.arctan2(local[0], local[2]), np.arctan2(local[1], np.hypot(local[0], local[2]))]), (-70, -45), (70, 45))
            ease = resolve_ease("smooth")
            return {"look": lambda tau: start + (goal - start) * ease(tau / duration)}
        return NodeAction(self, m3.number(duration, "duration", above=0), "look_toward", build)

    def feel(self, mood: str, duration: float = 0.3) -> NodeAction:
        """Change the expression: neutral, happy, joy, sad, worried or surprised."""
        if mood not in MOODS:
            raise InvalidParameterError(f"Unknown mood '{mood}'.", suggestion=f"Use one of {list(MOODS)}.")
        goal = np.array(MOODS[mood])
        return self._channel("feel", duration, "mood", lambda a, u: np.array([a[0] + (goal[0] - a[0]) * u, *(goal[1:] if u > .4 else a[1:])]))

    def wave(self, duration: float = 1.5) -> NodeAction:
        """Lift one arm (or wing, or the trunk) and wave."""
        return self._channel("wave", duration, "wave", lambda _, u: min(1.0, u * 5, (1 - u) * 5))

    def jump(self, height: float = 0.3, duration: float = 0.7) -> NodeAction:
        """Hop once on the spot, ``height`` metres high, bending the knees before and after."""
        h = m3.number(height, "height", above=0)

        def f(_: Any, u: float) -> float:
            if u < .2 or u > .8:  # negative values crouch
                v = u / .2 if u < .2 else (1 - u) / .2
                return -0.25 * float(np.sin(np.pi * v))
            v = (u - .2) / .6
            return h * 4 * v * (1 - v)
        return self._channel("jump", duration, "hop", f)

    def nod(self, times: int = 2, duration: float = 0.9, no: bool = False) -> NodeAction:
        """Say yes with the head, or shake it with ``no=True``."""
        axis = np.array([1.0, 0.0]) if no else np.array([0.0, 1.0])
        return self._channel("nod", duration, "nod", lambda _, u: axis * 14 * np.sin(2 * np.pi * times * u) * min(1, 4 * u, 4 * (1 - u)))

    def talk(self, duration: float = 2.0) -> NodeAction:
        """Move the mouth as if speaking."""
        return self._channel("talk", duration, "talk", lambda _, u: 0.0 if u >= 1 else float(
            np.clip(.5 + .6 * np.sin(u * duration * 21) * np.cos(u * duration * 8.3), 0, 1)))

    def _motion(self) -> tuple[float, float, float]:
        """How far off the ground, how squashed, and how much it is walking."""
        hop = float(self._get("hop"))
        return max(0.0, hop) / self.size_factor, max(0.0, -hop), float(self._get("go"))

    def _gaze(self) -> tuple[float, float]:
        yaw, pitch = self._get("look") + self._get("nod")
        return float(yaw), float(pitch)
