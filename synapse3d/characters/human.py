"""Cartoon person with a single smooth skin that bends at the joints."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import numpy as np

from ..animation.actions import NodeAction, Sampler
from ..animation.easing import resolve_ease
from ..animation.skinning import Pose, Rig, heat_weights
from ..core import math3d as m3
from ..core.math3d import Array, VecLike
from ..core.node import SceneNode
from ..geometry.fields import SDF
from ..geometry.mesh import Geometry, Mesh
from ..geometry.meshops import edges
from ..materials.pbr import PBRMaterial, parse_color
from .base import BLACK, Character, Face, blob, fur, part


def _bones() -> dict[str, tuple[Any, ...]]:
    out: dict[str, tuple[Any, ...]] = {"hips": ((0, .84, 0), (0, .96, 0)), "spine": ((0, .96, 0), (0, 1.16, 0), "hips"),
                                       "chest": ((0, 1.16, 0), (0, 1.40, 0), "spine")}
    for side, s in (("left", 1), ("right", -1)):  # the person's own left is +X
        out |= {f"{side}_arm": ((.17 * s, 1.31, 0), (.335 * s, 1.085, 0), "chest"),
                f"{side}_forearm": ((.335 * s, 1.085, 0), (.50 * s, .86, 0), f"{side}_arm"),
                f"{side}_leg": ((.088 * s, .84, 0), (.095 * s, .46, .008), "hips"),
                f"{side}_shin": ((.095 * s, .46, .008), (.10 * s, .08, 0), f"{side}_leg"),
                f"{side}_foot": ((.10 * s, .08, 0), (.105 * s, .04, .15), f"{side}_shin")}
    return out


def _seams(v: Array) -> list[Array]:
    """Signed distances to the waistband, shoe tops, collar and sleeve ends (NaN where a seam does not apply).
    Positive is upward."""
    x, y = np.abs(v[:, 0]), v[:, 1]
    return [np.where(x < .21, y - .925, np.nan), np.where(y < .3, y - .115, np.nan), np.where(x < .12, y - 1.385, np.nan),
            np.where(x > .19, y - 1.16 + (x - .28) * .9, np.nan)]


@lru_cache(maxsize=1)
def _figure() -> tuple[Array, Any, Array]:
    """Skin mesh in the rest pose and its bone weights."""
    trunk = SDF.ellipsoid((.165, .20, .115), (0, 1.17, 0)).blend(SDF.ellipsoid((.15, .13, .115), (0, .90, 0)),
                                                                 SDF.capsule((0, 1.3, 0), (0, 1.46, 0), .052), softness=.14)
    limbs = []
    for s in (-1, 1):
        limbs += [SDF.capsule((.15 * s, 1.31, 0), (.335 * s, 1.085, 0), .056, .045).blend(
            SDF.capsule((.335 * s, 1.085, 0), (.475 * s, .895, 0), .045, .036), SDF.ellipsoid((.047, .055, .04), (.51 * s, .85, .005)), softness=.03),
            SDF.capsule((.088 * s, .84, 0), (.095 * s, .46, .008), .086, .060).blend(
                SDF.capsule((.095 * s, .46, .008), (.10 * s, .10, 0), .060, .045), softness=.04)]
    feet = [SDF.capsule((.10 * s, .052, -.02), (.108 * s, .048, .13), .056, .05) for s in (-1, 1)]
    shape = trunk.blend(*limbs, softness=.05).blend(*feet, softness=.03)
    v, f = shape.mesh(110).geometry.welded
    for line in _seams(v):  # slide the nearest vertices onto the edges of the clothes, for clean lines
        e = edges(f)[0]
        a, b = line[e[:, 0]], line[e[:, 1]]
        cross = np.flatnonzero((a * b < 0) & np.isfinite(a * b))
        e, a, b = e[cross], a[cross], b[cross]
        point = v[e[:, 0]] + (v[e[:, 1]] - v[e[:, 0]]) * (a / (a - b))[:, None]
        first = np.abs(a) <= np.abs(b)
        v[np.where(first, e[:, 0], e[:, 1])] = point
    bones = list(_bones().values())
    return v, f, heat_weights(v, f, np.array([b[0] for b in bones], dtype=float), np.array([b[1] for b in bones], dtype=float))


class Human(Character):
    """Cartoon person, about 1.7 m tall at size 1.

    ``rig`` bends single joints (see ``rig.names``); :meth:`pose_to` does that as an action, on top of walking.
    ``Human(shirt="tomato", trousers="#334155", skin="#8d5a3a", hair="#222222")`` sets the colours.
    """

    step_length = 1.35
    pace = 1.25

    def __init__(self, name: str | None = None, size: float = 1.0, skin: Any = "#e0ac86", shirt: Any = "#3b82f6", trousers: Any = "#334155",
                 shoes: Any = "#f8fafc", hair: Any = "#4a2f20", long_hair: bool = False) -> None:
        super().__init__(name, size)
        v, f, weights = _figure()
        waist, ankle, collar, sleeve = _seams(v)
        parts: list[tuple[Any, Any]] = [(shirt, np.ones(len(v), dtype=bool)), (skin, sleeve < 1e-6), (skin, collar > -1e-6),
                                        (trousers, waist < 1e-6), (shoes, ankle < 1e-6)]
        colors = np.zeros((len(v), 3))
        for color, where in parts:
            colors[where] = parse_color(color)
        self.skin = Mesh(Geometry.from_arrays(v, f, colors, crease=80, watertight=True), PBRMaterial(roughness=.7), "skin")
        self.rig = Rig(self.skin, _bones(), weights)
        self.body.add(self.skin)
        self.head = h = part("head", (0, 1.43, 0))
        self.body.add(h)
        self.eye_height = 1.6
        h.add(blob((.150, .168, .152), skin, (0, .145, .012)), blob((.022, .020, .022), skin, (0, .125, .166), 20))
        for s in (-1, 1):
            h.add(blob((.022, .036, .026), skin, (.150 * s, .14, .0), 20), blob((.028, .017, .012), "#e88f86", (.082 * s, .098, .138), 16))
        cap = (SDF.ellipsoid((.166, .180, .170), (0, .165, -.012)) - SDF.box((.5, .26, .3), (0, .06, .165), .04)) - SDF.box((.5, .3, .5), (0, -.10, 0), .03)
        if long_hair:
            cap = cap.blend(SDF.ellipsoid((.150, .20, .075), (0, .03, -.105)), softness=.06)
        h.add(cap.mesh(44, fur(hair, .6), "hair"))
        self.face = Face(h, (.056, .150, .147), .021, (0, .066, .149), .036, hair)
        for eye in self.face.eyes:
            eye.add(blob((.021, .025, .006), BLACK, (0, 0, .004), 16))
        self._base["bend"] = {}
        self._start()

    def pose_to(self, angles: Mapping[str, VecLike], duration: float = 0.5) -> NodeAction:
        """Action: bend joints by ``{bone: (x, y, z)}`` degrees and keep them there. ``{}`` relaxes."""
        goal = {self.rig._check(k): m3.vec(a, 3, k) for k, a in angles.items()}
        ease = resolve_ease("smooth")

        def f(start: dict[str, Array], u: float) -> dict[str, Array]:
            zero = np.zeros(3)
            return {k: start.get(k, zero) + (goal.get(k, zero) - start.get(k, zero)) * ease(u) for k in {**start, **goal}}
        return self._channel("pose_to", duration, "bend", f)

    def reach_for(self, target: SceneNode | VecLike, duration: float = 0.7, hand: str = "right") -> NodeAction:
        """Action: put the ``"right"`` or ``"left"`` hand on something within reach."""
        bone, ease = self.rig._check(f"{hand}_forearm"), resolve_ease("smooth")
        upper = f"{hand}_arm"

        def build() -> dict[str, Sampler]:
            start = self._get("bend")
            now = self.rig.current
            solved = self.rig._reach(now, bone, self.rig._local(target), 2, True)
            rest = self._stance(0.0, 0.0, 0.0, 0.0)
            goal = {k: m3.quat_to_euler(m3.quat_mul(solved[k], m3.quat_inv(m3.quat_from_euler(rest.get(k, np.zeros(3)))))) for k in (upper, bone)}

            def bend(tau: float) -> dict[str, Array]:
                u, out = ease(tau / duration), dict(start)
                for k in goal:
                    a = m3.quat_from_euler(start.get(k, np.zeros(3)))
                    out[k] = m3.quat_to_euler(m3.quat_slerp(a, m3.quat_from_euler(goal[k]), u))
                return out
            return {"bend": bend}
        return NodeAction(self, m3.number(duration, "duration", above=0), "reach_for", build)

    def hold(self, node: SceneNode, hand: str = "right", offset: VecLike = (0, 0, 0)) -> Human:
        """Keep an object in one hand."""
        self.rig.hold(node, self.rig._check(f"{hand}_forearm"), offset)
        return self

    @staticmethod
    def _stance(phase: float, go: float, crouch: float, wave: float, t: float = 0.0) -> dict[str, Array]:
        out: dict[str, Array] = {"hips": np.array([0, 5 * go * np.sin(phase), 0]), "chest": np.array([3 * go + 20 * crouch, -9 * go * np.sin(phase), 0])}
        for side, s, shift in (("left", 1, 0.0), ("right", -1, np.pi)):
            a = phase + shift
            knee = go * (8 + 52 * max(0.0, np.cos(a)) ** 1.5)
            squat = 60 * min(1.0, crouch * 4)
            leg = -27 * np.sin(a) * go - squat * .5
            out[f"{side}_leg"] = np.array([leg, 0, 0])
            out[f"{side}_shin"] = np.array([knee + squat, 0, 0])
            out[f"{side}_foot"] = np.array([-(leg + knee + squat) * .55, 0, 0])
            swing = 26 * np.sin(a) * go
            out[f"{side}_arm"] = np.array([swing, 0, -29.0 * s])
            out[f"{side}_forearm"] = np.array([-10 - 22 * go, 0, 0])
        if wave > 0:
            out["right_arm"] = out["right_arm"] * (1 - wave) + np.array([0, 0, -88.0]) * wave
            out["right_forearm"] = out["right_forearm"] * (1 - wave) + np.array([0, 0, -58 + 24 * np.sin(11 * t)]) * wave
        return out

    def _pose(self, t: float) -> None:
        up, crouch, go = self._motion()
        phase = self._phase()
        angles = self._stance(phase, go, crouch, float(self._get("wave")), t)
        pose: Pose = {n: m3.IDENTITY_QUAT for n in self.rig.names}
        for k, a in angles.items():
            pose[k] = m3.quat_from_euler(a)
        for k, a in self._get("bend").items():
            pose[k] = m3.quat_mul(m3.quat_from_euler(a), pose[k])
        pose["chest"] = m3.quat_mul(pose["chest"], m3.quat_axis_angle((1, 0, 0), 1.2 * np.sin(1.6 * t)))
        self.rig._apply(pose)
        placed = self.rig._solve(pose)
        # stand on the lower foot
        soles = []
        for side, s in (("left", 1), ("right", -1)):
            q, shift = placed[f"{side}_foot"]
            soles += [float((m3.quat_rotate(q, p) + shift)[1]) for p in ((.10 * s, -.004, -.05), (.107 * s, -.004, .15))]
        self.body.position = (0, up - min(soles), 0)
        q, shift = placed["chest"]
        self.head.position = m3.quat_rotate(q, (0, 1.43, 0)) + shift
        yaw, pitch = self._gaze()
        look = m3.quat_mul(m3.quat_axis_angle((0, 1, 0), yaw), m3.quat_axis_angle((1, 0, 0), -pitch + 1.2 * np.sin(1.1 * t)))
        self.head.quaternion = look
        self._express(self.face, t)


