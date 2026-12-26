"""Timeline of clips. Every value is a pure function of time, so scrubbing in any order is exact."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from ..core import math3d as m3
from ..core.errors import AnimationConflictError, SceneGraphError
from ..core.node import SceneNode

if TYPE_CHECKING:
    from ..core.scene import Scene
    from .actions import Action

_EPS = 1e-9


class Span(NamedTuple):
    """Start and end of something on the timeline, in seconds."""

    start: float
    end: float


@dataclass(frozen=True)
class Clip:
    """Value of one channel of one node over ``[start, start + duration]``, held afterwards.

    ``late`` clips are evaluated after all others because they read world positions (aiming, IK).
    """

    node: SceneNode
    channel: str
    start: float
    duration: float
    sample: Callable[[float], Any]
    label: str
    late: bool = False


class Timeline:
    """Clips grouped by node and channel."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.tracks: dict[tuple[int, str], list[Clip]] = {}
        self.cursor = 0.0
        self.end = 0.0

    @property
    def clips(self) -> list[Clip]:
        """All clips."""
        return [c for track in self.tracks.values() for c in track]

    @property
    def animated_nodes(self) -> list[SceneNode]:
        """Nodes with at least one clip."""
        return list({id(c.node): c.node for c in self.clips}.values())

    def schedule(self, action: Action, at: float | None) -> Span:
        """Bind an action to the timeline. If anything fails, the timeline is left unchanged."""
        start = self.cursor if at is None else m3.number(at, "at", minimum=0)
        saved = ({k: list(v) for k, v in self.tracks.items()}, {id(n): set(n._animated) for n in self.scene.nodes})
        try:
            end = action.bind(start, self)
        except Exception:
            self.tracks = saved[0]
            for node in self.scene.nodes:
                node._animated = saved[1].get(id(node), set())
                node._over = {}
            raise
        finally:
            self.evaluate(self.scene.time)
        for node in self.scene.nodes:
            node._pending = [a for a in node._pending if not a.bound]
        self.cursor = max(self.cursor, end)
        self.end = max(self.end, end)
        return Span(start, end)

    def add_clip(self, clip: Clip) -> None:
        """Insert a clip, refusing overlaps on the same channel."""
        if clip.node.scene is not self.scene:
            raise SceneGraphError(f"'{clip.node.name}' is not in this scene, so it cannot be animated.",
                                  suggestion="Call .add_to(scene) before scheduling animation.")
        track = self.tracks.setdefault((id(clip.node), clip.channel), [])
        for other in track:
            if other.start + other.duration > clip.start + _EPS:
                raise AnimationConflictError(
                    f"'{clip.label}' and '{other.label}' both drive {clip.channel} of '{clip.node.name}'.",
                    existing=(other.start, other.start + other.duration),
                    requested=(clip.start, clip.start + clip.duration),
                    suggestion=f"Start the new action at {other.start + other.duration:g} s or later, "
                               "and schedule actions on one object in time order.")
        track.append(clip)
        clip.node._animated.add(clip.channel)

    def evaluate(self, t: float) -> None:
        """Write the animated values for time ``t`` into the nodes."""
        late: list[tuple[int, int, Clip]] = []
        nodes = {id(c.node): c.node for c in self.clips}
        for node in nodes.values():
            node._over = {}
        for n, track in enumerate(self.tracks.values()):
            active = None
            for clip in track:
                if clip.start <= t + 1e-12:
                    active = clip
            if active is None:
                continue
            if active.late:
                depth, p = 0, active.node._parent
                while p is not None:
                    depth, p = depth + 1, p._parent
                late.append((depth, n, active))
            else:
                active.node._over[active.channel] = self._value(active, t)
        for _, _, clip in sorted(late, key=lambda x: x[:2]):
            clip.node._over[clip.channel] = self._value(clip, t)

    @staticmethod
    def _value(clip: Clip, t: float) -> Any:
        return clip.sample(min(max(0.0, t - clip.start), clip.duration))
