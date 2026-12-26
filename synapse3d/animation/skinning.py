"""Bones that bend a mesh smoothly: automatic weights, dual-quaternion skinning and posing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, Self

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from ..core import math3d as m3
from ..core.errors import GeometryOperationError, IKTargetUnreachableError, InvalidParameterError
from ..core.math3d import Array, VecLike
from ..core.node import SceneNode
from ..geometry import meshops as ops
from ..geometry.mesh import Geometry, Mesh
from .actions import NodeAction, Sampler
from .easing import Ease, EaseFn, resolve_ease
from .rigging import solve_ccd

Pose = dict[str, Array]


class Bone(NamedTuple):
    """Segment from ``head`` (the joint it turns about) to ``tail``, in the mesh's local space at rest."""

    head: Array
    tail: Array
    parent: str | None


def heat_weights(v: Array, f: Any, heads: Array, tails: Array) -> Array:
    """How strongly each bone pulls each vertex (rows add up to 1).

    Every bone heats the skin nearest to it and the heat spreads along the surface, so an arm resting against
    the body does not drag the body along.
    """
    d = tails - heads
    n2 = np.maximum(np.einsum("ij,ij->i", d, d), 1e-18)
    u = np.clip(np.einsum("nbk,bk->nb", v[:, None] - heads, d) / n2, 0, 1)
    dist = np.linalg.norm(v[:, None] - heads - u[..., None] * d, axis=2)
    nearest = dist.min(axis=1)
    p = (dist <= nearest[:, None] * 1.001 + 1e-9).astype(np.float64)
    p /= p.sum(axis=1, keepdims=True)
    area = np.bincount(f.ravel(), np.repeat(ops.face_normals(v, f)[1] / 3, 3), len(v)) + 1e-12
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = f[:, (k + 1) % 3], f[:, (k + 2) % 3], f[:, k]
        a, b = v[i] - v[o], v[j] - v[o]
        cot = np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-12)
        w = np.clip(cot / 2, 1e-3, 1e3)
        rows += [i, j, i, j]
        cols += [j, i, i, j]
        vals += [-w, -w, w, w]
    lap = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(v),) * 2)
    heat = area / np.maximum(nearest, 1e-3 * float(np.ptp(v, axis=0).max())) ** 2
    out = np.asarray(splu(sp.csc_matrix(lap + sp.diags(heat))).solve(heat[:, None] * p))
    out[out < 0.01] = 0
    return out / out.sum(axis=1, keepdims=True)


def _quat_mul(a: Array, b: Array) -> Array:
    x, y = a[..., :3], b[..., :3]
    w = a[..., 3] * b[..., 3] - np.einsum("...i,...i->...", x, y)
    return np.concatenate([a[..., 3:] * y + b[..., 3:] * x + np.cross(x, y), w[..., None]], axis=-1)


def skin(points: Array, weights: Array, rotations: Array, shifts: Array) -> Array:
    """Dual-quaternion skinning: blends rotations as rotations, so twisted joints do not collapse."""
    dual = 0.5 * _quat_mul(np.column_stack([shifts, np.zeros(len(shifts))]), rotations)
    main = rotations[weights.argmax(axis=1)]
    w = weights * np.where(main @ rotations.T < 0, -1.0, 1.0)
    real, d = w @ rotations, w @ dual
    length = np.linalg.norm(real, axis=1, keepdims=True)
    real, d = real / length, d / length
    r, s = real[:, :3], real[:, 3:]
    moved = points + 2 * np.cross(r, np.cross(r, points) + s * points)
    return moved + 2 * (s * d[:, :3] - d[:, 3:] * r + np.cross(r, d[:, :3]))


class Rig:
    """Skeleton inside a mesh.

    ``bones`` maps a name to ``(head, tail)`` or ``(head, tail, parent)`` in the mesh's local space. Angles are
    ``(x, y, z)`` degrees about the mesh's own axes, relative to the parent bone; ``(0, 0, 0)`` is the rest pose.
    """

    def __init__(self, mesh: Mesh, bones: Mapping[str, Sequence[Any]], weights: Array | None = None) -> None:
        if not bones:
            raise InvalidParameterError("A rig needs at least one bone.", suggestion="Pass {'spine': ((0,0,0), (0,1,0))}.")
        self.mesh = mesh
        self.bones: dict[str, Bone] = {}
        for name, spec in bones.items():
            if len(spec) not in (2, 3):
                raise InvalidParameterError(f"Bone '{name}' must be (head, tail) or (head, tail, parent).",
                                            suggestion="e.g. 'forearm': ((0.5,0,0), (1,0,0), 'upper_arm').")
            parent = spec[2] if len(spec) == 3 else None
            if parent is not None and parent not in self.bones:
                raise InvalidParameterError(f"Bone '{name}' has the unknown parent '{parent}'.", bones=list(self.bones),
                                            suggestion="List parents before their children.")
            self.bones[name] = Bone(m3.vec(spec[0], 3, "head"), m3.vec(spec[1], 3, "tail"), parent)
        self.names = list(self.bones)
        self.rest = mesh.geometry
        v, f = self.rest.welded
        if weights is None:
            heads, tails = (np.array([b[i] for b in self.bones.values()]) for i in (0, 1))
            try:
                weights = heat_weights(v, f, heads, tails)
            except RuntimeError as exc:
                raise GeometryOperationError(f"The bone weights could not be computed: {exc}",
                                             suggestion="Clean the mesh first with mesh.repair() or mesh.remesh().") from exc
        self.weights = np.asarray(weights, dtype=np.float64)
        if self.weights.shape != (len(v), len(self.bones)):
            raise InvalidParameterError("Weights need one row per shared vertex and one column per bone.",
                                        expected=(len(v), len(self.bones)), got=self.weights.shape, suggestion="Leave weights out.")
        self._drawn = self.rest.lift(self.weights)
        mesh._base["pose"] = {n: m3.IDENTITY_QUAT.copy() for n in self.names}

    # --- posing ------------------------------------------------------------------------------------------

    @property
    def current(self) -> Pose:
        """Local rotation of every bone at the scene's current time."""
        return dict(self.mesh._get("pose"))

    def _check(self, name: str) -> str:
        if name not in self.bones:
            raise InvalidParameterError(f"There is no bone '{name}'.", bones=self.names, suggestion="Use a listed bone.")
        return name

    def _merge(self, start: Pose, angles: Mapping[str, VecLike]) -> Pose:
        out = dict(start)
        for name, a in angles.items():
            out[self._check(name)] = m3.quat_from_euler(m3.vec(a, 3, f"angles of '{name}'"))
        return out

    def _solve(self, pose: Pose) -> dict[str, tuple[Array, Array]]:
        """Rotation and shift of every bone in mesh space."""
        out: dict[str, tuple[Array, Array]] = {}
        for name, bone in self.bones.items():
            q, t = out[bone.parent] if bone.parent else (m3.IDENTITY_QUAT, np.zeros(3))
            joint = m3.quat_rotate(q, bone.head) + t
            q = m3.quat_mul(q, pose[name])
            out[name] = (q, joint - m3.quat_rotate(q, bone.head))
        return out

    def _shape(self, pose: Pose) -> Geometry:
        placed = self._solve(pose)
        q, t = (np.array([placed[n][i] for n in self.names]) for i in (0, 1))
        return self.rest.deformed(skin(self.rest.positions, self._drawn, q, t))

    def pose(self, angles: Mapping[str, VecLike], keep: bool = False) -> Self:
        """Bend the mesh now. Bones left out go back to rest unless ``keep``."""
        start = self.current if keep else {n: m3.IDENTITY_QUAT for n in self.names}
        self._apply(self._merge(start, angles))
        return self

    def _apply(self, pose: Pose) -> None:
        self.mesh._set("pose", pose)
        self.mesh.geometry = self._shape(pose)

    def _action(self, duration: float, label: str, path: Callable[[], Callable[[float], Pose]]) -> NodeAction:
        def build() -> dict[str, Sampler]:
            at = path()
            return {"pose": at, "geometry": lambda tau: self._shape(at(tau))}
        return NodeAction(self.mesh, duration, label, build)

    def pose_to(self, angles: Mapping[str, VecLike], duration: float = 0.6, ease: EaseFn | str = Ease.SMOOTH) -> NodeAction:
        """Action: move to a pose. Bones left out stay as they are."""
        d, e = m3.number(duration, "duration", above=0), resolve_ease(ease)

        def path() -> Callable[[float], Pose]:
            a = self.current
            b = self._merge(a, angles)
            return lambda tau: {n: m3.quat_slerp(a[n], b[n], e(tau / d)) for n in self.names}
        return self._action(d, "pose_to", path)

    def move(self, f: Callable[[float], Mapping[str, VecLike]], duration: float) -> NodeAction:
        """Action: ``f(seconds) -> {bone: angles}`` for anything periodic, such as a walk."""
        def path() -> Callable[[float], Pose]:
            a = self.current
            return lambda tau: self._merge(a, f(tau))
        return self._action(m3.number(duration, "duration", above=0), "move", path)

    # --- reaching and holding ----------------------------------------------------------------------------

    def tip(self, bone: str) -> Array:
        """World position of a bone's far end."""
        q, t = self._solve(self.current)[self._check(bone)]
        return m3.transform_points(self.mesh.world_matrix, (m3.quat_rotate(q, self.bones[bone].tail) + t)[None])[0]

    def _reach(self, start: Pose, bone: str, goal: Array, length: int, strict: bool) -> Pose:
        chain = [self._check(bone)]
        while len(chain) < length and self.bones[chain[-1]].parent:
            chain.append(self.bones[chain[-1]].parent)  # type: ignore[arg-type]
        chain.reverse()
        placed = self._solve(start)
        points = [m3.quat_rotate(placed[n][0], self.bones[n].head) + placed[n][1] for n in chain]
        points.append(m3.quat_rotate(placed[bone][0], self.bones[bone].tail) + placed[bone][1])
        solved = solve_ccd(np.array(points), goal, 60, 1e-4)
        if strict and np.linalg.norm(solved[-1] - goal) > 0.01 * max(np.linalg.norm(np.diff(points, axis=0), axis=1).sum(), 1e-9):
            raise IKTargetUnreachableError(f"'{bone}' cannot reach the target.", missing=float(np.linalg.norm(solved[-1] - goal)),
                                           suggestion="Move the target or the character closer, or use a longer chain (length=).")
        out = dict(start)
        parent = self.bones[chain[0]].parent
        q = placed[parent][0] if parent else m3.IDENTITY_QUAT
        for i, name in enumerate(chain):
            b = self.bones[name]
            tail = b.tail if i == len(chain) - 1 else self.bones[chain[i + 1]].head
            now = m3.quat_mul(q, start[name])
            turned = m3.quat_mul(m3.quat_between(m3.quat_rotate(now, tail - b.head), solved[i + 1] - solved[i]), now)
            out[name] = m3.normalize(m3.quat_mul(m3.quat_inv(q), turned))
            q = turned
        return out

    def _local(self, target: SceneNode | VecLike) -> Array:
        world = np.asarray(target.center if isinstance(target, SceneNode) else m3.vec(target, 3, "target"))
        return m3.transform_points(np.linalg.inv(self.mesh.world_matrix), world[None])[0]

    def reach(self, bone: str, target: SceneNode | VecLike, length: int = 2) -> Self:
        """Bend now so the end of ``bone`` touches a world position, using ``length`` bones."""
        self._apply(self._reach(self.current, bone, self._local(target), length, True))
        return self

    def reach_for(self, bone: str, target: SceneNode | VecLike, duration: float = 0.8, length: int = 2,
                  ease: EaseFn | str = Ease.SMOOTH) -> NodeAction:
        """Action: move the end of ``bone`` to a world position."""
        d, e = m3.number(duration, "duration", above=0), resolve_ease(ease)

        def path() -> Callable[[float], Pose]:
            a = self.current
            b = self._reach(a, bone, self._local(target), length, True)
            return lambda tau: {n: m3.quat_slerp(a[n], b[n], e(tau / d)) for n in self.names}
        return self._action(d, "reach_for", path)

    def hold(self, node: SceneNode, bone: str, offset: VecLike = (0, 0, 0)) -> Self:
        """Keep ``node`` in the hand (or on the head...): it follows the end of ``bone``."""
        self._check(bone)
        shift = m3.vec(offset, 3, "offset")

        def follow(n: Any, t: float) -> None:
            q, _ = self._solve(self.current)[bone]
            turn = m3.quat_mul(self.mesh.world_quaternion, q)
            n._set_world(m3.compose(self.tip(bone) + m3.quat_rotate(turn, shift), turn, np.ones(3)))
        node.add_updater(follow)
        return self
