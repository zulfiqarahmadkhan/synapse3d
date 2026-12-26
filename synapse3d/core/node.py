"""SceneNode: hierarchy, transforms, semantic bounds, sockets and anchors."""

from __future__ import annotations

import copy
import difflib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from . import math3d as m3
from .errors import AnimationConflictError, InvalidParameterError, InvalidSocketError, SceneGraphError
from .math3d import Array, VecLike

if TYPE_CHECKING:
    from ..animation.actions import Action, Animator
    from ..geometry.mesh import Mesh
    from .scene import Scene

SIDES: dict[str, tuple[int, int]] = {
    "left": (0, -1), "right": (0, 1), "bottom": (1, -1), "top": (1, 1), "back": (2, -1), "front": (2, 1),
}
OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top", "front": "back", "back": "front"}


class AutoName(str):
    """A default name. Unlike a name chosen by the user, it gets a number when a sibling already uses it."""


class Anchor(np.ndarray):
    """A world-space point that remembers which side of which node it came from.

    It is a normal 3-vector, so ``table.top_center + (0, 0.1, 0)`` works and keeps the meaning "on top of".
    ``move_to`` uses the side to line up the matching face of the moving object.
    """

    side: str | None
    node: SceneNode | None

    def __new__(cls, value: VecLike, side: str | None = None, node: SceneNode | None = None) -> Anchor:
        obj = np.array(value, dtype=np.float64).view(cls)
        obj.side, obj.node = side, node
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        self.side = getattr(obj, "side", None)
        self.node = getattr(obj, "node", None)


@dataclass(frozen=True)
class Bounds:
    """World axis-aligned bounding box."""

    min: Array
    max: Array

    @property
    def size(self) -> Array:
        """Width (X), height (Y), depth (Z)."""
        return self.max - self.min

    @property
    def center(self) -> Array:
        """Centre of the box."""
        return (self.min + self.max) / 2

    @property
    def corners(self) -> Array:
        """The 8 corners, X varying fastest."""
        lo, hi = self.min, self.max
        return np.array([[(lo, hi)[i & 1][0], (lo, hi)[i >> 1 & 1][1], (lo, hi)[i >> 2 & 1][2]] for i in range(8)])

    def overlaps(self, other: Bounds, tol: float = 0.0) -> bool:
        """True when the boxes intersect or come within ``tol``."""
        return bool(np.all(self.min <= other.max + tol) and np.all(other.min <= self.max + tol))


@dataclass(frozen=True)
class OrientedBounds:
    """Box aligned with a node's own axes. ``axes`` columns are unit local X, Y, Z in world space."""

    center: Array
    half_size: Array
    axes: Array

    @property
    def corners(self) -> Array:
        """The 8 world-space corners."""
        signs = np.array([[(-1, 1)[i & 1], (-1, 1)[i >> 1 & 1], (-1, 1)[i >> 2 & 1]] for i in range(8)])
        return self.center + (signs * self.half_size) @ self.axes.T


class SceneNode:
    """Anything with a transform: meshes, groups, lights, cameras and joints.

    Setters and placement methods return ``self`` so calls chain. Positions are local to the parent;
    everything named ``world_*``, plus ``bounds`` and the ``*_center`` anchors, is in world space.
    """

    kind = "node"
    forward_sign = 1.0  # +Z is the front; cameras and lights use -1

    def __init__(self, name: str | None = None) -> None:
        self._name = name or self.kind
        self._explicit_name = name is not None and not isinstance(name, AutoName)
        self._parent: SceneNode | None = None
        self._children: list[SceneNode] = []
        self._scene: Scene | None = None  # set on the scene root only
        self._base: dict[str, Any] = {"position": np.zeros(3), "rotation": m3.IDENTITY_QUAT.copy(),
                                      "scale": np.ones(3), "opacity": 1.0}
        self._over: dict[str, Any] = {}  # animated values at the scene's current time
        self._animated: set[str] = set()
        self._pending: list[Action] = []
        self._sockets: dict[str, Array] = {}
        self.fixed = False
        self.allow_floating = False
        self.visible = True
        self.ghost = False  # effects such as rain: drawn, but ignored by layout checks
        self._updaters: list[Callable[[Any, float], None]] = []
        self._attached = False  # joined with attach_to: moves with the host but is not part of its shape

    def __repr__(self) -> str:
        p = np.round(self.world_position, 3).tolist()
        return f"<{type(self).__name__} '{self.name}' at {p}>"

    # --- identity and hierarchy --------------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Name, unique among siblings."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        if self._parent is not None and any(c is not self and c._name == value for c in self._parent._children):
            raise SceneGraphError(f"The name '{value}' is already used by a sibling.",
                                  suggestion="Choose a unique name.")
        self._name, self._explicit_name = value, True

    def named(self, name: str) -> Self:
        """Set the name and return ``self``."""
        self.name = name
        return self

    @property
    def parent(self) -> SceneNode | None:
        """Parent node; ``None`` for a detached node or one placed directly in the scene."""
        return None if self._parent is None or self._parent._scene is not None else self._parent

    @property
    def children(self) -> tuple[SceneNode, ...]:
        """Direct children."""
        return tuple(self._children)

    @property
    def scene(self) -> Scene | None:
        """The scene this node belongs to, if any."""
        node: SceneNode = self
        while node._parent is not None:
            node = node._parent
        return node._scene

    @property
    def assembly(self) -> SceneNode:
        """Top-level ancestor: the unit that layout and collision checks treat as one object."""
        node = self
        while node.parent is not None:
            node = node.parent
        return node

    def walk(self) -> Iterator[SceneNode]:
        """This node and all descendants, parents first."""
        yield self
        for child in self._children:
            yield from child.walk()

    def meshes(self, attached: bool = True) -> Iterator[Mesh]:
        """Every mesh in this subtree. ``attached=False`` leaves out things joined with ``attach_to``."""
        from ..geometry.mesh import Mesh

        if isinstance(self, Mesh):
            yield self
        for child in self._children:
            if child.ghost and not self.ghost:  # e.g. fur, which does not count for layout
                continue
            if attached or not child._attached:
                yield from child.meshes(attached)

    def _hull_points(self, attached: bool = True) -> Array | None:
        pts = [m3.transform_points(m.world_matrix, m.geometry.hull_vertices) for m in self.meshes(attached)]
        return np.vstack(pts) if pts else None

    def add(self, *nodes: SceneNode) -> Self:
        """Add children. Their transforms are read as relative to this node."""
        for node in nodes:
            if not isinstance(node, SceneNode):
                raise SceneGraphError(f"Can only add scene nodes, got {type(node).__name__}.",
                                      suggestion="Pass a Mesh, Group, Light or Camera.")
            ancestor: SceneNode | None = self
            while ancestor is not None:
                if ancestor is node:
                    raise SceneGraphError(f"Adding '{node.name}' to '{self.name}' would create a cycle.",
                                          suggestion="A node cannot contain itself or its ancestors.")
                ancestor = ancestor._parent
            taken = {c._name for c in self._children if c is not node}
            if node._name in taken:
                if node._explicit_name:
                    raise SceneGraphError(f"'{self.name}' already has a child named '{node.name}'.",
                                          suggestion="Give each object a unique name.")
                i = 2
                while f"{node._name}_{i}" in taken:
                    i += 1
                node._name = f"{node._name}_{i}"
            node.detach()
            node._parent = self
            self._children.append(node)
        return self

    def add_to(self, parent: SceneNode | Scene) -> Self:
        """Add this node to a scene or another node and return ``self``."""
        if not hasattr(parent, "add"):
            raise SceneGraphError(f"Can only add to a scene or a node, got {parent!r}.", suggestion="e.g. box.add_to(scene).")
        parent.add(self)
        return self

    def detach(self) -> Self:
        """Remove from the parent. The local transform is kept."""
        if self._parent is not None:
            if self._animated and self.scene is not None:
                raise AnimationConflictError(f"'{self.name}' is animated and cannot be re-parented.",
                                             suggestion="Build the hierarchy first, then add animation.")
            self._parent._children.remove(self)
            self._parent = None
            self._attached = False
        return self

    def reparent(self, parent: SceneNode | Scene) -> Self:
        """Move under ``parent`` while keeping the world transform."""
        world = self.world_matrix
        parent.add(self)
        self._set_world(world)
        return self

    def clone(self, name: str | None = None) -> Self:
        """Independent, detached copy of this subtree, without animation."""
        parent, self._parent = self._parent, None
        try:
            out = copy.deepcopy(self)
        finally:
            self._parent = parent
        for node in out.walk():
            node._over, node._animated, node._pending = {}, set(), []
        out._explicit_name = name is not None
        out._name = name or self._name
        return out

    # --- local transform ---------------------------------------------------------------------------------

    def _get(self, channel: str) -> Any:
        return self._over.get(channel, self._base[channel])

    def _set(self, channel: str, value: Any) -> None:
        if channel in self._animated:
            raise AnimationConflictError(
                f"'{self.name}'.{channel} is already animated, so its rest value can no longer change.",
                suggestion="Place objects before scheduling animation, or animate the change with obj.animate.")
        self._base[channel] = value

    @property
    def position(self) -> Array:
        """Position relative to the parent."""
        return self._get("position").copy()

    @position.setter
    def position(self, value: VecLike) -> None:
        self._set("position", m3.vec(value, 3, "position"))

    @property
    def quaternion(self) -> Array:
        """Rotation relative to the parent as ``(x, y, z, w)``."""
        return self._get("rotation").copy()

    @quaternion.setter
    def quaternion(self, value: VecLike) -> None:
        self._set("rotation", m3.normalize(m3.vec(value, 4, "quaternion")))

    @property
    def rotation(self) -> Array:
        """Rotation as intrinsic X-Y-Z Euler angles in degrees."""
        return m3.quat_to_euler(self._get("rotation"))

    @rotation.setter
    def rotation(self, value: VecLike) -> None:
        self._set("rotation", m3.quat_from_euler(m3.vec(value, 3, "rotation")))

    @property
    def scale(self) -> Array:
        """Scale factors."""
        return self._get("scale").copy()

    @scale.setter
    def scale(self, value: float | VecLike) -> None:
        s = m3.vec([value] * 3 if np.isscalar(value) else value, 3, "scale")
        if np.any(s <= 0):
            raise InvalidParameterError("Scale factors must be positive.", scale=s,
                                        suggestion="Use mesh.mirror(axis) to flip an object.")
        self._set("scale", s)

    @property
    def opacity(self) -> float:
        """Opacity multiplier for this node, 0..1."""
        return float(self._get("opacity"))

    @opacity.setter
    def opacity(self, value: float) -> None:
        self._set("opacity", m3.number(value, "opacity", minimum=0, maximum=1))

    def translate(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Self:
        """Shift by metres in the parent's axes."""
        self.position = self.position + m3.vec((x, y, z), 3, "translation")
        return self

    def rotate(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Self:
        """Rotate by degrees about the node's own axes."""
        self.quaternion = m3.quat_mul(self.quaternion, m3.quat_from_euler(m3.vec((x, y, z), 3, "rotation")))
        return self

    def scale_by(self, factor: float | VecLike) -> Self:
        """Multiply the scale."""
        self.scale = self.scale * m3.vec([factor] * 3 if np.isscalar(factor) else factor, 3, "factor")
        return self

    # --- world transform ---------------------------------------------------------------------------------

    @property
    def local_matrix(self) -> Array:
        """4x4 matrix relative to the parent."""
        return m3.compose(self._get("position"), self._get("rotation"), self._get("scale"))

    @property
    def world_matrix(self) -> Array:
        """4x4 matrix from local to world space."""
        local = self.local_matrix
        return local if self._parent is None else self._parent.world_matrix @ local

    @property
    def world_position(self) -> Array:
        """World position of the node's origin."""
        return self.world_matrix[:3, 3].copy()

    @property
    def world_quaternion(self) -> Array:
        """World rotation as ``(x, y, z, w)``."""
        return m3.decompose(self.world_matrix)[1]

    @property
    def local_axes(self) -> Array:
        """3x3 matrix whose columns are the node's unit X, Y and Z axes in world space."""
        return m3.quat_to_matrix(self.world_quaternion)

    @property
    def forward(self) -> Array:
        """World direction the node faces."""
        return self.local_axes[:, 2] * self.forward_sign

    def _parent_matrix(self) -> Array:
        return np.eye(4) if self._parent is None else self._parent.world_matrix

    def _world_to_parent(self, point: VecLike) -> Array:
        return np.linalg.solve(self._parent_matrix(), np.array([*point, 1.0]))[:3]

    def _set_world(self, matrix: Array) -> None:
        p, q, s = m3.decompose(np.linalg.solve(self._parent_matrix(), matrix))
        self.position, self.quaternion, self.scale = p, q, s

    def _set_world_quaternion(self, q: Array) -> None:
        parent = m3.decompose(self._parent_matrix())[1]
        self.quaternion = m3.quat_mul(m3.quat_inv(parent), q)

    def _move_world(self, delta: VecLike) -> None:
        self.position = self._world_to_parent(self.world_position + np.asarray(delta))

    def place_at(self, position: VecLike) -> Self:
        """Put the node's origin at a world position."""
        self.position = self._world_to_parent(m3.vec(position, 3, "position"))
        return self

    # --- bounds and anchors ------------------------------------------------------------------------------

    @property
    def bounds(self) -> Bounds:
        """World axis-aligned bounds of the whole subtree. A node without meshes is a point."""
        return self._bounds(True)

    def _bounds(self, attached: bool) -> Bounds:
        pts = self._hull_points(attached)
        if pts is None:
            p = self.world_position
            return Bounds(p, p.copy())
        return Bounds(pts.min(axis=0), pts.max(axis=0))

    @property
    def obb(self) -> OrientedBounds:
        """Bounding box aligned with the node's own axes."""
        return self._obb(True)

    def _obb(self, attached: bool) -> OrientedBounds:
        axes, origin = self.local_axes, self.world_position
        pts = self._hull_points(attached)
        if pts is None:
            return OrientedBounds(origin, np.zeros(3), axes)
        local = (pts - origin) @ axes
        lo, hi = local.min(axis=0), local.max(axis=0)
        return OrientedBounds(origin + axes @ ((lo + hi) / 2), (hi - lo) / 2, axes)

    @property
    def size(self) -> Array:
        """World width, height and depth."""
        return self.bounds.size

    def anchor(self, side: str) -> Anchor:
        """Middle of a semantic side.

        ``top`` and ``bottom`` follow gravity (world Y). ``left``/``right``/``front``/``back`` follow the
        node's own axes, so the front of a turned chair is still its front. Things joined with
        ``attach_to`` do not count: the top of a table stays the table top after a lamp is attached.
        """
        if side == "center":
            return Anchor(self._bounds(False).center, "center", self)
        if side not in SIDES:
            raise InvalidParameterError(f"Unknown side '{side}'.", suggestion=f"Use one of {[*SIDES, 'center']}.")
        axis, sign = SIDES[side]
        if axis == 1:
            b = self._bounds(False)
            p = b.center
            p[1] = b.max[1] if sign > 0 else b.min[1]
            return Anchor(p, side, self)
        o = self._obb(False)
        return Anchor(o.center + o.axes[:, axis] * o.half_size[axis] * sign, side, self)

    @property
    def center(self) -> Anchor:
        """Centre of the world bounds."""
        return self.anchor("center")

    @property
    def top_center(self) -> Anchor:
        """Middle of the top."""
        return self.anchor("top")

    @property
    def bottom_center(self) -> Anchor:
        """Middle of the bottom."""
        return self.anchor("bottom")

    @property
    def front_center(self) -> Anchor:
        """Middle of the front (+Z) face."""
        return self.anchor("front")

    @property
    def back_center(self) -> Anchor:
        """Middle of the back (-Z) face."""
        return self.anchor("back")

    @property
    def left_center(self) -> Anchor:
        """Middle of the left (-X) face."""
        return self.anchor("left")

    @property
    def right_center(self) -> Anchor:
        """Middle of the right (+X) face."""
        return self.anchor("right")

    # --- sockets -----------------------------------------------------------------------------------------

    def add_socket(self, name: str, position: VecLike, rotation: VecLike = (0, 0, 0)) -> Self:
        """Define a named attachment frame in local coordinates."""
        self._sockets[name] = m3.compose(m3.vec(position, 3, "socket position"),
                                         m3.quat_from_euler(m3.vec(rotation, 3, "socket rotation")), np.ones(3))
        return self

    @property
    def sockets(self) -> dict[str, Anchor]:
        """World positions of all sockets, including the built-in ``top_center``, ``front_center``, ..."""
        names = [*(f"{s}_center" for s in SIDES), *self._sockets]
        return {n: Anchor(self.socket_matrix(n)[:3, 3], None, self) for n in names}

    def socket_matrix(self, name: str) -> Array:
        """World matrix of a socket. ``top_center`` and ``center_top`` are both accepted.

        Built-in side sockets are fixed to the object, so on a tilted object ``top_center`` tilts with it.
        """
        if name in self._sockets:
            return self.world_matrix @ self._sockets[name]
        words = [w for w in name.split("_") if w != "center"]
        if len(words) == 1 and words[0] in SIDES and "center" in name:
            axis, sign = SIDES[words[0]]
            box = self._obb(False)
            return m3.compose(box.center + box.axes[:, axis] * box.half_size[axis] * sign, self.world_quaternion, np.ones(3))
        names = [*self._sockets, *(f"{s}_center" for s in SIDES)]
        near = difflib.get_close_matches(name, names, n=1)
        raise InvalidSocketError(f"'{self.name}' has no socket '{name}'.", available=names,
                                 suggestion=(f"Did you mean '{near[0]}'? " if near else "")
                                 + f"Define it with obj.add_socket('{name}', position=(x, y, z)).")

    # --- layout and animation ----------------------------------------------------------------------------

    def place_on(self, target: SceneNode, offset: Sequence[float] = (0, 0), align: str = "center",
                 settle: bool = True) -> Self:
        """Rest this object on ``target``. See :func:`synapse3d.layout.constraints.place_on`."""
        from ..layout import constraints

        constraints.place_on(self, target, offset, align, settle)
        return self

    def attach_to(self, target: SceneNode, socket_name: str, offset: VecLike = (0, 0, 0),
                  own_socket: str | None = None) -> Self:
        """Parent this node to a socket. See :func:`synapse3d.layout.constraints.attach_to`."""
        from ..layout import constraints

        constraints.attach_to(self, target, socket_name, offset, own_socket)
        return self

    def facing(self, target: SceneNode | VecLike, lock_up: bool = True) -> Self:
        """Turn the front toward a node or point. ``lock_up`` keeps the object upright."""
        from ..layout import constraints

        constraints.facing(self, target, lock_up)
        return self

    def look_at(self, target: SceneNode | VecLike) -> Self:
        """Aim the forward axis exactly at a node or point (tilting if needed)."""
        return self.facing(target, lock_up=False)

    def place_next_to(self, target: SceneNode, side: str = "right", gap: float = 0.05,
                      align_bottom: bool = True) -> Self:
        """Put this object beside ``target`` with an exact clearance."""
        from ..layout import constraints

        constraints.place_next_to(self, target, side, gap, align_bottom)
        return self

    def align_with(self, target: SceneNode, *sides: str) -> Self:
        """Line up the named sides (or ``center_x``/``center_y``/``center_z``) with ``target``."""
        from ..layout import constraints

        constraints.align_with(self, target, *sides)
        return self

    def set_fixed(self, fixed: bool = True) -> Self:
        """Mark as immovable scenery, such as a floor or wall. Fixed objects need no support."""
        self.fixed = fixed
        return self

    def set_floating(self, allowed: bool = True) -> Self:
        """Declare that hanging in the air is intended, so ``inspect()`` does not report it."""
        self.allow_floating = allowed
        return self

    def set_ghost(self, ghost: bool = True) -> Self:
        """Draw this object but leave it out of collision, support and camera checks."""
        for node in self.walk():
            node.ghost = ghost
        return self

    def add_updater(self, update: Callable[[Any, float], None]) -> Self:
        """Call ``update(node, t)`` after the timeline for every frame, e.g. to follow something or breathe.

        It must depend only on ``t`` and on other objects, never on earlier calls, so any frame can be drawn first.
        """
        if not callable(update):
            raise InvalidParameterError("An updater must be a function.", suggestion="Pass e.g. lambda node, t: node.rotate(y=1).")
        self._updaters.append(update)
        if self.scene is not None:
            update(self, self.scene.time)
        return self

    @property
    def animate(self) -> Animator:
        """Create animation actions for this node. Schedule them with ``scene.play`` or ``scene.parallel``."""
        from ..animation.actions import Animator

        return Animator(self)


class Group(SceneNode):
    """A named set of nodes that moves, and is checked, as one object."""

    kind = "group"

    def add_legs(self, leg: Mesh, inset: float = 0.05) -> Self:
        """Add four copies of ``leg`` under the corners of what the group holds now.

        ``inset`` is the distance from the edge of the top to the outside of each leg.
        """
        if not any(True for _ in self.meshes()):
            raise SceneGraphError(f"Group '{self.name}' is empty, so legs have nothing to support.",
                                  suggestion="Add the table top first, then call add_legs().")
        inset = m3.number(inset, "inset", minimum=0)
        inverse = np.linalg.inv(self.world_matrix)
        pts = np.vstack([m3.transform_points(inverse @ m.world_matrix, m.geometry.hull_vertices)
                         for m in self.meshes()])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        probe = leg.clone()
        b = probe.bounds
        half = b.size / 2
        if np.any((hi - lo)[[0, 2]] / 2 < inset + half[[0, 2]]):
            raise InvalidParameterError("The legs do not fit under the top at this inset.", inset=inset,
                                        top_size=hi - lo, suggestion="Use a smaller inset or thinner legs.")
        for x, z, tag in ((-1, -1, "back_left"), (1, -1, "back_right"), (-1, 1, "front_left"), (1, 1, "front_right")):
            copy_ = leg.clone(f"leg_{tag}")
            goal = np.array([lo[0] + inset + half[0] if x < 0 else hi[0] - inset - half[0],
                             lo[1] - half[1],
                             lo[2] + inset + half[2] if z < 0 else hi[2] - inset - half[2]])
            copy_.position = copy_.position + goal - b.center
            self.add(copy_)
        return self
