"""Relational placement: say where things go relative to each other instead of typing coordinates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..core import math3d as m3
from ..core.errors import InvalidParameterError, PlacementError, SpatialCollisionError
from ..core.math3d import Array, VecLike
from ..core.node import SIDES, SceneNode
from .collision import CONTACT_TOL, drop_distance, parts_of, separation

if TYPE_CHECKING:
    from ..core.scene import Scene


def target_point(target: SceneNode | VecLike) -> Array:
    """Centre of a node, or the point itself."""
    if isinstance(target, SceneNode):
        return np.asarray(target.center)
    return m3.vec(target, 3, "target")


def _need_node(node: object, role: str) -> None:
    if not isinstance(node, SceneNode):
        raise InvalidParameterError(f"{role} must be a scene node, got {node!r}.",
                                    suggestion="Pass the object itself, or look it up with scene.find('name').")


def _need_mesh(node: SceneNode, role: str) -> None:
    _need_node(node, role)
    if not any(True for _ in node.meshes()):
        raise PlacementError(f"{role} '{node.name}' has no geometry to place against.",
                             suggestion="Add a mesh to it first, or use place_at((x, y, z)).")


def place_on(obj: SceneNode, target: SceneNode, offset: Sequence[float] = (0, 0), align: str = "center",
             settle: bool = True) -> None:
    """Rest ``obj`` on ``target`` without a gap or overlap.

    ``offset`` is ``(x, z)`` in metres. ``align`` is ``"center"`` or an edge or corner such as ``"left"`` or
    ``"front_right"``, which lines up the footprints. ``settle=True`` lowers the object until it touches the
    real surface; ``settle=False`` uses the highest point of the target.
    """
    _need_mesh(obj, "Object")
    _need_mesh(target, "Target")
    if target in obj.walk():
        raise PlacementError(f"'{obj.name}' cannot be placed on itself.", suggestion="Choose another target.")
    dx, dz = m3.vec(offset, 2, "offset")
    b, t = obj.bounds, target.bounds
    goal = t.center + (dx, 0, dz)
    for word in align.split("_"):
        if word == "center":
            continue
        if word not in SIDES or SIDES[word][0] == 1:
            raise InvalidParameterError(f"Unknown align '{align}'.",
                                        suggestion="Use 'center', 'left', 'right', 'front', 'back' or e.g. 'front_left'.")
        axis, sign = SIDES[word]
        goal[axis] += sign * (t.size[axis] - b.size[axis]) / 2
    move = goal - b.center
    move[1] = t.max[1] - b.min[1]
    if settle:
        lift = move + (0, 1e-3, 0)
        own = set(map(id, obj.meshes()))
        # an object already attached somewhere inside the target must not rest on itself
        rest = [p for m in target.meshes() if id(m) not in own for p in _own_part(m)]
        landed = drop_distance([p.moved(lift) for p in parts_of(obj)], [rest])
        if landed is None:
            raise PlacementError(
                f"'{obj.name}' would miss '{target.name}' and fall.", offset=(dx, dz),
                object_size_xz=b.size[[0, 2]], target_size_xz=t.size[[0, 2]],
                suggestion=f"Keep |offset| within about ({t.size[0] / 2:.3g}, {t.size[2] / 2:.3g}), "
                           "or use settle=False to allow it.")
        move = lift - (0, landed[0], 0)
    obj._move_world(move)


def _own_part(mesh: SceneNode) -> list:
    kids, mesh._children = mesh._children, []
    try:
        return parts_of(mesh)
    finally:
        mesh._children = kids


def attach_to(obj: SceneNode, target: SceneNode, socket_name: str, offset: VecLike = (0, 0, 0),
              own_socket: str | None = None) -> None:
    """Parent ``obj`` to a socket of ``target`` so it follows every move.

    The origin of ``obj`` goes to the socket unless ``own_socket`` names another point, for example
    ``"bottom_center"``. ``offset`` is in the socket's axes. The object takes over the socket's rotation.
    """
    _need_node(target, "Target")
    frame = target.socket_matrix(socket_name)
    shift = m3.vec(offset, 3, "offset")
    if own_socket is not None:
        obj.socket_matrix(own_socket)  # fail before changing the hierarchy
    target.add(obj)
    obj._attached = True
    q_socket = m3.decompose(frame)[1]
    if own_socket is not None and own_socket in obj._sockets:
        q_socket = m3.quat_mul(q_socket, m3.quat_inv(m3.quat_from_matrix(obj._sockets[own_socket][:3, :3])))
    obj._set_world_quaternion(q_socket)
    own = obj.world_position if own_socket is None else obj.socket_matrix(own_socket)[:3, 3]
    obj._move_world(frame[:3, 3] + m3.quat_rotate(m3.decompose(frame)[1], shift) - own)


def facing(obj: SceneNode, target: SceneNode | VecLike, lock_up: bool = True) -> None:
    """Turn the front of ``obj`` toward a node or point. ``lock_up`` turns about Y only."""
    direction = target_point(target) - obj.world_position
    if lock_up:
        direction[1] = 0
    if np.linalg.norm(direction) < 1e-9:
        raise PlacementError(f"'{obj.name}' is directly above, below or at the target, so 'facing' has no direction.",
                             suggestion="Move the object sideways first, or use look_at().")
    obj._set_world_quaternion(m3.quat_look(direction, forward_sign=obj.forward_sign))


def place_next_to(obj: SceneNode, target: SceneNode, side: str = "right", gap: float = 0.05,
                  align_bottom: bool = True) -> None:
    """Put ``obj`` beside ``target`` with exactly ``gap`` metres between their extents along that side.

    Sides follow the target's own axes. Bottoms are lined up unless ``align_bottom`` is False (then centres).
    """
    _need_mesh(obj, "Object")
    _need_mesh(target, "Target")
    if side not in SIDES:
        raise InvalidParameterError(f"Unknown side '{side}'.", suggestion=f"Use one of {list(SIDES)}.")
    gap = m3.number(gap, "gap", minimum=0)
    axis, sign = SIDES[side]
    d = np.array([0.0, sign, 0.0]) if axis == 1 else target.local_axes[:, axis] * sign
    t_pts, o_pts = target._hull_points(), obj._hull_points()
    assert t_pts is not None and o_pts is not None  # checked by _need_mesh
    move = np.asarray(target.center) - np.asarray(obj.center)
    if axis != 1 and align_bottom:
        move[1] = t_pts[:, 1].min() - o_pts[:, 1].min()
    move = move + d * ((t_pts @ d).max() + gap - ((o_pts + move) @ d).min())
    obj._move_world(move)


def align_with(obj: SceneNode, target: SceneNode, *sides: str) -> None:
    """Line up world extents, e.g. ``"left"``, ``"top"`` or ``"center_x"``. Other axes stay put."""
    if not sides:
        raise InvalidParameterError("align_with needs at least one side.", suggestion="e.g. a.align_with(b, 'left').")
    _need_node(target, "Target")
    b, t = obj.bounds, target.bounds
    move = np.zeros(3)
    for side in sides:
        if side in SIDES:
            axis, sign = SIDES[side]
            move[axis] = t.max[axis] - b.max[axis] if sign > 0 else t.min[axis] - b.min[axis]
        elif side in ("center_x", "center_y", "center_z"):
            axis = "xyz".index(side[-1])
            move[axis] = t.center[axis] - b.center[axis]
        else:
            raise InvalidParameterError(f"Unknown side '{side}'.",
                                        suggestion=f"Use one of {[*SIDES, 'center_x', 'center_y', 'center_z']}.")
    obj._move_world(move)


def distribute(nodes: Sequence[SceneNode], axis: str = "x", gap: float | None = None) -> None:
    """Space nodes along a world axis in the given order.

    With ``gap`` each one follows the previous at that clearance. Without it the first and last stay put and
    the gaps between them become equal.
    """
    if axis not in ("x", "y", "z"):
        raise InvalidParameterError(f"Unknown axis '{axis}'.", suggestion="Use 'x', 'y' or 'z'.")
    k = "xyz".index(axis)
    if len(nodes) < 2:
        return
    b = [n.bounds for n in nodes]
    if gap is None:
        room = b[-1].max[k] - b[0].min[k] - sum(x.size[k] for x in b)
        gap = room / (len(nodes) - 1)
        if gap < -CONTACT_TOL:
            raise PlacementError("The nodes do not fit between the first and the last one.", missing_m=-room,
                                 suggestion=f"Move the ends {-room:.3g} m further apart or pass gap=.")
    cursor = b[0].max[k]
    for node, box in zip(nodes[1:], b[1:], strict=True):
        move = np.zeros(3)
        move[k] = cursor + gap - box.min[k]
        node._move_world(move)
        cursor += gap + box.size[k]


def resolve_collisions(scene: Scene, mode: str = "push_apart", max_iterations: int = 50) -> int:
    """Separate overlapping top-level objects, or raise if ``mode="raise"``. Returns the number of moves.

    The smaller object moves and fixed objects never do. Objects are pushed sideways, or up when that is
    shorter, but never down, so resting objects are not pushed through the floor.
    """
    if mode not in ("push_apart", "raise"):
        raise InvalidParameterError(f"Unknown mode '{mode}'.", suggestion="Use 'push_apart' or 'raise'.")
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    sideways = np.column_stack([np.cos(angles), np.zeros(16), np.sin(angles)])
    moves = 0
    parts = {id(n): parts_of(n) for n in scene.objects}
    for _ in range(max_iterations):
        found = False
        for i, a in enumerate(scene.objects):
            for b in scene.objects[i + 1:]:
                if (a.fixed and b.fixed) or not a.bounds.overlaps(b.bounds):
                    continue
                free = separation(parts[id(a)], parts[id(b)])
                if free is None or free[0] <= CONTACT_TOL:
                    continue
                if mode == "raise":
                    raise SpatialCollisionError(f"'{a.name}' and '{b.name}' overlap.", overlap_m=free[0],
                                                move_a_by=free[1] * free[0],
                                                suggestion=f"Move '{a.name}' by {np.round(free[1] * free[0], 4).tolist()} "
                                                           "or call scene.resolve_collisions().")
                found = True
                volume = [float(np.prod(n.bounds.size)) for n in (a, b)]
                mover, other = (a, b) if b.fixed or (not a.fixed and volume[0] <= volume[1]) else (b, a)
                flat = np.asarray(mover.center) - np.asarray(other.center)
                flat[1] = 0
                dirs = np.vstack([sideways, m3.normalize(flat, (1, 0, 0)), m3.UP])
                shift = separation(parts[id(mover)], parts[id(other)], dirs)
                if shift is not None:
                    mover._move_world(shift[1] * (shift[0] + 1e-5))
                    parts[id(mover)] = parts_of(mover)
                    moves += 1
        if not found:
            return moves
    raise SpatialCollisionError("Some objects could not be separated.", iterations=max_iterations,
                                suggestion="There is too little free space. Remove objects or enlarge the area.")
