"""Film-style camera work: a list of shots with hard cuts, moves and tracking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core import math3d as m3
from ..core.errors import InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import SceneNode
from .actions import Sampler
from .easing import resolve_ease
from .timeline import Clip

if TYPE_CHECKING:
    from ..core.scene import Scene


@dataclass(frozen=True)
class Shot:
    """One camera setup lasting ``seconds``.

    ``eye`` is the camera position and ``look`` what it points at: a position or a node, which it keeps following.
    Give ``to_eye``, ``to_look`` or ``to_fov`` to move, pan or zoom during the shot. ``follow`` makes ``eye`` an
    offset from that node, so the camera travels along. ``shake`` adds a hand-held wobble in degrees.
    """

    seconds: float
    eye: VecLike
    look: SceneNode | VecLike
    to_eye: VecLike | None = None
    to_look: SceneNode | VecLike | None = None
    fov: float = 40.0
    to_fov: float | None = None
    follow: SceneNode | None = None
    shake: float = 0.0
    ease: Any = "smooth"


def _point(target: SceneNode | VecLike) -> Array:
    if isinstance(target, SceneNode):
        return np.asarray(target.center if any(True for _ in target.meshes()) else target.world_position, dtype=float)
    return m3.vec(target, 3, "look")


def film(scene: Scene, shots: Sequence[Shot], at: float = 0.0) -> float:
    """Put the shots one after another on the camera, with hard cuts, and return the end time."""
    cam = scene.camera
    start = m3.number(at, "at", minimum=0)
    if not shots or not all(isinstance(s, Shot) for s in shots):
        raise InvalidParameterError("film() needs a list of Shot objects.", suggestion="e.g. scene.film([s3d.Shot(2, (0, 1, 5), hero)]).")
    clips = []
    for i, s in enumerate(shots):
        d = m3.number(s.seconds, "seconds", above=0)
        eye = m3.vec(s.eye, 3, "eye")
        end = eye if s.to_eye is None else m3.vec(s.to_eye, 3, "to_eye")
        zoom = m3.number(s.fov, "fov", minimum=1, maximum=170), m3.number(s.fov if s.to_fov is None else s.to_fov, "to_fov", minimum=1, maximum=170)
        ease = resolve_ease(s.ease)
        base = s.follow
        if any(isinstance(x, SceneNode) and x.scene is not scene for x in (s.look, s.to_look, s.follow)):
            raise InvalidParameterError(f"Shot {i + 1} uses an object that is not in this scene.", suggestion="Call .add_to(scene) first.")

        def place(tau: float, eye: Array = eye, end: Array = end, d: float = d, ease: Any = ease, base: SceneNode | None = base) -> Array:
            p = eye + (end - eye) * ease(tau / d)
            return p + base.world_position if base is not None else p

        def turn(tau: float, s: Shot = s, d: float = d, ease: Any = ease, place: Any = place, seed: int = i) -> Array:
            goal = _point(s.look)
            if s.to_look is not None:
                goal = goal + (_point(s.to_look) - goal) * ease(tau / d)
            q = m3.quat_look(goal - place(tau), forward_sign=-1)
            if s.shake:
                a = s.shake * np.array([np.sin(2.1 * tau + seed) + .5 * np.sin(5.3 * tau), np.sin(1.7 * tau + 2 * seed) + .5 * np.sin(4.1 * tau + 1), 0]) / 1.5
                q = m3.quat_mul(q, m3.quat_from_euler(a))
            return q

        def lens(tau: float, zoom: tuple[float, float] = zoom, d: float = d, ease: Any = ease) -> float:
            return zoom[0] + (zoom[1] - zoom[0]) * ease(tau / d)
        channels: dict[str, Sampler] = {"position": place, "rotation": turn, "fov": lens}
        clips += [Clip(cam, c, start, d, f, f"shot {i + 1}", c != "fov") for c, f in channels.items()]
        start += d
    saved = {k: list(v) for k, v in scene.timeline.tracks.items()}, set(cam._animated)
    try:
        for clip in clips:
            scene.timeline.add_clip(clip)
    except Exception:
        scene.timeline.tracks, cam._animated = saved
        raise
    scene.timeline.end = max(scene.timeline.end, start)
    scene.evaluate(scene.time)
    return start
