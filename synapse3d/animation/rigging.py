"""Rigid limbs with inverse kinematics: closed-form for two bones, CCD for longer chains."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core import math3d as m3
from ..core.errors import IKTargetUnreachableError, InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import Group, SceneNode
from ..geometry.primitives import Capsule, Sphere
from ..layout.constraints import target_point
from ..materials.pbr import PBRMaterial
from .actions import Action, NodeAction, Parallel
from .easing import Ease, EaseFn, resolve_ease


class Joint(SceneNode):
    """Pivot in a limb. The bone it drives points along the joint's local +Y."""

    kind = "joint"


def solve_two_bone(root: Array, l1: float, l2: float, target: Array, bend: Array) -> Array:
    """Joint positions ``[root, elbow, tip]`` from the law of cosines. The elbow points toward ``bend``."""
    line = target - root
    dist = float(np.clip(np.linalg.norm(line), abs(l1 - l2) + 1e-12, l1 + l2))
    d = m3.normalize(line, (0, 1, 0))
    side = bend - d * np.dot(bend, d)
    if np.linalg.norm(side) < 1e-9:
        side = np.cross(d, (1, 0, 0) if abs(d[0]) < 0.9 else (0, 0, 1))
    side = m3.normalize(side)
    along = (l1 * l1 - l2 * l2 + dist * dist) / (2 * dist)
    height = np.sqrt(max(0.0, l1 * l1 - along * along))
    return np.array([root, root + d * along + side * height, root + d * dist])


def solve_ccd(points: Array, target: Array, iterations: int = 400, tol: float = 1e-6) -> Array:
    """Cyclic Coordinate Descent: turn each joint in turn so the tip points at ``target``."""
    p = np.array(points, dtype=np.float64)
    line = target - p[0]
    straight = np.linalg.norm(np.cross(p[1:] - p[0], m3.normalize(line, (0, 1, 0))), axis=1).max()
    if straight < 1e-6 and np.linalg.norm(p[-1] - target) > tol:  # a straight chain cannot start to fold
        d = m3.normalize(p[1] - p[0])
        side = m3.normalize(np.cross(d, (1, 0, 0) if abs(d[0]) < 0.9 else (0, 0, 1)))
        for i in range(1, len(p) - 1):
            r = m3.quat_to_matrix(m3.quat_axis_angle(side, 3.0))
            p[i + 1:] = (p[i + 1:] - p[i]) @ r.T + p[i]
    for _ in range(iterations):
        for i in range(len(p) - 2, -1, -1):
            to_tip, to_goal = p[-1] - p[i], target - p[i]
            if np.linalg.norm(to_tip) < 1e-9 or np.linalg.norm(to_goal) < 1e-9:
                continue
            r = m3.quat_to_matrix(m3.quat_between(to_tip, to_goal))
            p[i + 1:] = (p[i + 1:] - p[i]) @ r.T + p[i]
        if np.linalg.norm(p[-1] - target) < tol:
            break
    return p


class Limb(Group):
    """Chain of rigid bones that starts at the group's origin and points up (+Y) at rest.

    Attach a hand or tool to ``limb.tip``. ``bend`` is the world direction the elbow prefers when the
    limb starts out straight.
    """

    kind = "limb"

    def __init__(self, lengths: Sequence[float] = (0.5, 0.45), radius: float = 0.05,
                 material: PBRMaterial | None = None, joint_material: PBRMaterial | None = None,
                 bend: VecLike = (0, 0, 1), name: str | None = None) -> None:
        super().__init__(name)
        if len(lengths) < 2:
            raise InvalidParameterError("A limb needs at least two bones.", suggestion="e.g. lengths=(0.5, 0.4).")
        self.lengths = [m3.number(x, "bone length", above=0) for x in lengths]
        r = m3.number(radius, "radius", above=0)
        self.bend = m3.normalize(m3.vec(bend, 3, "bend"))
        self.joints: list[Joint] = []
        parent: SceneNode = self
        for i, length in enumerate(self.lengths):
            joint = Joint(f"joint_{i + 1}")
            joint.position = (0, self.lengths[i - 1] if i else 0, 0)
            parent.add(joint)
            Sphere(r * 1.15, joint_material or material, f"pivot_{i + 1}", segments=32).add_to(joint)
            bone = Capsule(r, max(length, 2.05 * r), material, f"bone_{i + 1}", segments=32)
            bone.position = (0, length / 2, 0)
            bone.add_to(joint)
            self.joints.append(joint)
            parent = joint
        self.tip = Joint("tip")
        self.tip.position = (0, self.lengths[-1], 0)
        parent.add(self.tip)

    @property
    def reach(self) -> tuple[float, float]:
        """Smallest and largest distance from the shoulder that the tip can touch."""
        longest = max(self.lengths)
        return max(0.0, 2 * longest - sum(self.lengths)) * self._unit, sum(self.lengths) * self._unit

    @property
    def _unit(self) -> float:
        s = m3.decompose(self.world_matrix)[2]
        if not np.allclose(s, s[0]):
            raise InvalidParameterError("A limb with uneven scale cannot use IK.", scale=s,
                                        suggestion="Scale x, y and z by the same factor.")
        return float(abs(s[0]))

    def _points(self) -> Array:
        return np.array([n.world_position for n in (*self.joints, self.tip)])

    def _check_reach(self, target: Array) -> None:
        lo, hi = self.reach
        dist = float(np.linalg.norm(target - self.joints[0].world_position))
        if not lo - 1e-6 <= dist <= hi + 1e-6:
            raise IKTargetUnreachableError(
                f"'{self.name}' cannot reach the target.", distance=dist, min_reach=lo, max_reach=hi, target=target,
                suggestion=(f"Move the limb {dist - hi:.3g} m closer or lengthen the bones." if dist > hi
                            else f"Move the target at least {lo - dist:.3g} m further away."))

    def _solve(self, start: Array, rotations: list[Array], target: Array) -> list[Array]:
        """World rotation of every joint for a tip position, starting from a known pose."""
        lengths = np.linalg.norm(np.diff(start, axis=0), axis=1)
        if len(lengths) == 2:
            line = m3.normalize(start[2] - start[0], (0, 1, 0))
            elbow = start[1] - start[0]
            elbow = elbow - line * np.dot(elbow, line)
            bend = elbow if np.linalg.norm(elbow) > 1e-6 else self.bend
            pts = solve_two_bone(start[0], float(lengths[0]), float(lengths[1]), target, bend)
        else:
            pts = solve_ccd(start, target)
        return [m3.quat_mul(m3.quat_between(start[i + 1] - start[i], pts[i + 1] - pts[i]), q)
                for i, q in enumerate(rotations)]

    def _to_local(self, world: list[Array]) -> list[Array]:
        base = self.world_quaternion
        return [m3.quat_mul(m3.quat_inv(p), q) for p, q in zip([base, *world[:-1]], world, strict=True)]

    def pose(self, target: SceneNode | VecLike) -> Limb:
        """Bend the limb now so the tip touches ``target``. Use before scheduling animation."""
        goal = target_point(target)
        self._check_reach(goal)
        world = self._solve(self._points(), [j.world_quaternion for j in self.joints], goal)
        for joint, q in zip(self.joints, self._to_local(world), strict=True):
            joint.quaternion = q
        return self

    def reach_for(self, target: SceneNode | VecLike, duration: float = 1.0,
                  ease: EaseFn | str = Ease.CUBIC_IN_OUT) -> Action:
        """Move the tip in a straight line to a point or the centre of a node.

        The limb's base may move at the same time; the tip still ends on the target.
        """
        d, fn = m3.number(duration, "duration", minimum=0), resolve_ease(ease)
        state: dict[str, object] = {}

        def prepare() -> None:
            goal = target_point(target)
            self._check_reach(goal)
            inverse = np.linalg.inv(self.world_matrix)
            state["points"] = m3.transform_points(inverse, self._points())
            base = m3.quat_inv(self.world_quaternion)
            state["rotations"] = [m3.quat_mul(base, j.world_quaternion) for j in self.joints]
            state["tip"], state["goal"] = self.tip.world_position, goal
            state["memo"] = (None, None)

        def solve(tau: float) -> list[Array]:
            matrix = self.world_matrix
            key = (tau, matrix.tobytes())
            memo: tuple = state["memo"]  # type: ignore[assignment]
            if memo[0] != key:
                u = fn(tau / d) if d > 0 else 1.0
                tip, goal = np.asarray(state["tip"]), np.asarray(state["goal"])
                base = self.world_quaternion
                world = self._solve(m3.transform_points(matrix, np.asarray(state["points"])),
                                    [m3.quat_mul(base, q) for q in state["rotations"]],  # type: ignore[attr-defined]
                                    tip + (goal - tip) * u)
                memo = (key, self._to_local(world))
                state["memo"] = memo
            return memo[1]

        def builder(i: int):  # type: ignore[no-untyped-def]
            def build():  # type: ignore[no-untyped-def]
                if i == 0:
                    prepare()
                return {"rotation": lambda tau: solve(tau)[i]}
            return build
        return Parallel([NodeAction(j, d, "reach_for", builder(i), late=True) for i, j in enumerate(self.joints)])
