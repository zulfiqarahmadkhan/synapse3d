"""Scene: the root of the graph, plus lights, camera, timeline, inspection and output."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np

from ..materials.pbr import parse_color
from . import math3d as m3
from .errors import InvalidParameterError, SceneGraphError
from .math3d import Array, VecLike
from .node import SceneNode

if TYPE_CHECKING:
    from ..animation.actions import Action
    from ..animation.shots import Shot
    from ..animation.timeline import Span
    from ..geometry.mesh import Mesh
    from ..inspect.diagnostics import SpatialReport, TimelineReport
    from ..physics.simulate import SimulationResult

LightKind = Literal["directional", "point", "spot", "ambient"]


class Light(SceneNode):
    """Light source. Directional and spot lights shine along their forward axis (local -Z)."""

    kind = "light"
    forward_sign = -1.0

    def __init__(self, light: LightKind = "directional", color: Any = "#ffffff", intensity: float = 1.0,
                 shadows: bool = False, name: str | None = None, cone: float = 40.0) -> None:
        super().__init__(name or f"{light}_light")
        self._explicit_name = name is not None
        if light not in ("directional", "point", "spot", "ambient"):
            raise InvalidParameterError(f"Unknown light '{light}'.",
                                        suggestion="Use 'directional', 'point', 'spot' or 'ambient'.")
        self.light: LightKind = light
        self.color = parse_color(color)
        self.intensity = m3.number(intensity, "intensity", minimum=0)
        self.cone = m3.number(cone, "cone", above=0, maximum=89)
        self.shadows = shadows
        #: shadow blur in realistic renders: angle of the sun in degrees, or bulb radius in metres
        self.softness = 1.5
        self.radius = 0.04


class Camera(SceneNode):
    """Perspective camera looking along its local -Z. ``fov`` is the vertical angle in degrees."""

    kind = "camera"
    forward_sign = -1.0

    def __init__(self, fov: float = 40.0, name: str | None = None) -> None:
        super().__init__(name)
        self._base["fov"] = 40.0
        self.fov = fov
        #: nearest and farthest visible distance; raise ``near`` in very large scenes to avoid flicker
        self.clip: tuple[float, float] = (0.01, 1000.0)

    @property
    def fov(self) -> float:
        """Vertical field of view in degrees; smaller zooms in."""
        return float(self._get("fov"))

    @fov.setter
    def fov(self, value: float) -> None:
        self._set("fov", m3.number(value, "fov", minimum=1, maximum=170))

    def frame(self, *nodes: SceneNode, margin: float = 1.15, aspect: float | None = None) -> Self:
        """Move back or forth along the view direction until all ``nodes`` fit in the picture."""
        boxes = [n.bounds for n in nodes]
        if not boxes:
            raise InvalidParameterError("frame() needs at least one node.", suggestion="e.g. camera.frame(table).")
        corners = np.vstack([b.corners for b in boxes])
        center = (corners.min(axis=0) + corners.max(axis=0)) / 2
        if aspect is None:
            aspect = self.scene.resolution[0] / self.scene.resolution[1] if self.scene else 16 / 9
        ty = np.tan(np.radians(self.fov) / 2) / m3.number(margin, "margin", minimum=1)
        local = (corners - center) @ self.local_axes
        need = np.maximum(np.abs(local[:, 0]) / (ty * aspect), np.abs(local[:, 1]) / ty) + local[:, 2]
        return self.place_at(center - self.forward * max(0.05, float(need.max())))

    def project(self, points: Array, width: int, height: int) -> tuple[Array, Array]:
        """World points to pixel coordinates, and their depth in front of the camera."""
        local = (points - self.world_position) @ self.local_axes
        depth = -local[:, 2]
        f = height / 2 / np.tan(np.radians(self.fov) / 2)
        z = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
        return np.column_stack([width / 2 + local[:, 0] / z * f, height / 2 - local[:, 1] / z * f]), depth


def _is_gradient(value: Any) -> bool:
    return isinstance(value, (tuple, list)) and len(value) == 2


class Scene:
    """Container for a 3D world with a camera, a timeline and output settings.

    Units are metres, seconds and degrees; Y is up.
    """

    def __init__(self, resolution: tuple[int, int] = (1280, 720), fps: int = 30, background: Any = "#0f172a") -> None:
        from ..animation.timeline import Timeline

        w, h = m3.vec(resolution, 2, "resolution")
        self.resolution = (int(m3.number(w, "width", minimum=16, maximum=8192)),
                           int(m3.number(h, "height", minimum=16, maximum=8192)))
        self.fps = int(m3.number(fps, "fps", minimum=1, maximum=240))
        self.background = background
        self.environment: str | Path = "studio"
        self.environment_intensity = 1.0
        #: fog as (density per metre, height or None, colour, forward glow); see :meth:`set_fog`
        self.fog: tuple[float, float | None, tuple[float, float, float], float] | None = None
        self._root = SceneNode("scene")
        self._root._scene = self
        self.timeline = Timeline(self)
        self._time = 0.0
        self._renderer: Any = None
        self.camera = Camera(name="camera").place_at((3, 2.2, 4)).look_at((0, 0.5, 0)).add_to(self)

    def __repr__(self) -> str:
        return f"<Scene {self.resolution[0]}x{self.resolution[1]}@{self.fps} with {[n.name for n in self.objects]}>"

    # --- graph -------------------------------------------------------------------------------------------

    def add(self, *nodes: SceneNode) -> Self:
        """Add top-level nodes. Their world transforms do not change."""
        self._root.add(*nodes)
        return self

    def remove(self, node: SceneNode) -> Self:
        """Take a node out of the scene."""
        if node.scene is not self:
            raise SceneGraphError(f"'{node.name}' is not in this scene.", suggestion="Check the node.")
        node.detach()
        return self

    @property
    def background(self) -> Any:
        """One colour, or ``(top, bottom)`` for a vertical gradient. It can be changed between frames."""
        return self._background

    @background.setter
    def background(self, value: Any) -> None:
        self._background = tuple(parse_color(c) for c in value) if _is_gradient(value) else parse_color(value)

    @property
    def nodes(self) -> list[SceneNode]:
        """Every node in the scene."""
        return list(self._root.walk())[1:]

    @property
    def objects(self) -> list[SceneNode]:
        """Top-level nodes that have geometry: the units used by layout and inspection."""
        return [n for n in self._root.children if not n.ghost and any(True for _ in n.meshes())]

    @property
    def lights(self) -> list[Light]:
        """All lights."""
        return [n for n in self.nodes if isinstance(n, Light)]

    def find(self, name: str) -> SceneNode:
        """First node called ``name``."""
        for node in self.nodes:
            if node.name == name:
                return node
        raise SceneGraphError(f"No node is called '{name}'.", names=[n.name for n in self.nodes][:50],
                              suggestion="Use one of the listed names.")

    # --- lighting ----------------------------------------------------------------------------------------

    def add_studio_lighting(self, intensity: float = 1.0, shadows: bool = True) -> Self:
        """Soft key, fill and rim lights around the origin, plus a studio environment for reflections."""
        k = m3.number(intensity, "intensity", minimum=0)
        self.add(Light("directional", "#fff4e5", 2.6 * k, shadows, "key_light").place_at((4, 6, 5)).look_at((0, 0, 0)),
                 Light("directional", "#dbe7ff", 0.7 * k, False, "fill_light").place_at((-5, 3, 3)).look_at((0, 0, 0)),
                 Light("directional", "#ffffff", 0.9 * k, False, "rim_light").place_at((-2, 4, -6)).look_at((0, 0, 0)))
        self.environment_intensity = k
        return self

    def set_environment(self, environment: str | Path = "studio", intensity: float = 1.0) -> Self:
        """Reflections and ambient light: ``"studio"``, ``"sky"``, ``"none"`` or a 2:1 panorama image file."""
        if str(environment) not in ("studio", "sky", "none") and not Path(environment).is_file():
            raise InvalidParameterError(f"Environment '{environment}' does not exist.",
                                        suggestion="Use 'studio', 'sky', 'none' or a path to a panorama image.")
        self.environment = environment
        self.environment_intensity = m3.number(intensity, "intensity", minimum=0)
        self._renderer = None
        return self

    def set_sun(self, elevation: float = 35.0, azimuth: float = 35.0, haze: float = 1.0, clouds: float = 0.0,
                intensity: float = 1.0, seed: int = 0) -> Light:
        """Real daylight: a sun ``elevation`` degrees high (3 is sunset, 60 is noon) and the sky that belongs to it.

        ``azimuth`` 0 puts the sun toward +Z and 90 toward +X. ``haze`` 0.5 is crisp and 5 is milky; ``clouds`` runs
        from 0 to 1. Replaces an earlier sun. The realistic renderer shows this sky; the fast one shows its colours.
        """
        from ..render.sky import daylight

        e = m3.number(elevation, "elevation", minimum=-8, maximum=90)
        args = (e, m3.number(azimuth, "azimuth") % 360, m3.number(haze, "haze", minimum=0, maximum=20),
                m3.number(clouds, "clouds", minimum=0, maximum=1), int(m3.number(seed, "seed", minimum=0)))
        for old in [x for x in self.lights if x.name == "sun"]:
            old.detach()
        day = daylight(*args)
        self.environment = "sun:" + ":".join(f"{a:g}" for a in args)
        self.environment_intensity = m3.number(intensity, "intensity", minimum=0)
        self._renderer = None
        peak = max(float(day.sun.max()), 1e-6)

        def shown(c: Array) -> tuple[float, float, float]:
            c = np.clip(c / max(1.0, float(c.max())), 0, 1)
            r, g, b = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)
            return float(r), float(g), float(b)
        self.background = shown(day.sky[day.sky.shape[0] // 5].mean(axis=0)), shown(day.sky[int(day.sky.shape[0] * 0.48)].mean(axis=0))
        sun = Light("directional", shown(day.sun / peak), peak * intensity if peak > 1e-5 else 0.0, True, "sun")
        sun.softness = 0.4
        sun.place_at(day.toward * 50).look_at((0, 0, 0))
        self.add(sun)
        return sun

    def set_fog(self, density: float = 0.04, height: float | None = 4.0, color: Any = "#ffffff", glow: float = 0.6) -> Self:
        """Mist that shows beams of light in realistic renders. ``density`` 0 turns it off.

        ``density`` is the share of light lost per metre near the ground. The mist thins out over ``height`` metres;
        ``None`` fills everything evenly. ``glow`` (0 to 0.9) brightens it when looking toward a light.
        """
        d = m3.number(density, "density", minimum=0, maximum=100)
        h = None if height is None else m3.number(height, "height", above=0)
        self.fog = (d, h, parse_color(color), m3.number(glow, "glow", minimum=-0.9, maximum=0.9)) if d > 0 else None
        return self

    # --- layout and inspection ---------------------------------------------------------------------------

    def resolve_collisions(self, mode: str = "push_apart") -> int:
        """Separate overlapping objects. See :func:`synapse3d.layout.constraints.resolve_collisions`."""
        from ..layout.constraints import resolve_collisions

        return resolve_collisions(self, mode)

    def inspect(self, time: float | None = None, subjects: Sequence[SceneNode] | None = None,
                include_internal: bool = False) -> SpatialReport:
        """Audit support, collisions and camera framing at ``time`` (default: the current time)."""
        from ..inspect.diagnostics import inspect_scene

        return inspect_scene(self, time, subjects, include_internal)

    def inspect_timeline(self, samples: int = 12) -> TimelineReport:
        """Run :meth:`inspect` at evenly spaced times to catch problems that appear only during motion."""
        from ..inspect.diagnostics import inspect_timeline

        return inspect_timeline(self, samples)

    # --- time --------------------------------------------------------------------------------------------

    @property
    def time(self) -> float:
        """Current time of the scene."""
        return self._time

    @property
    def duration(self) -> float:
        """End of the last scheduled action in seconds."""
        return self.timeline.end

    def evaluate(self, t: float) -> Self:
        """Pose every node for time ``t``. The result depends only on ``t``, never on earlier calls."""
        self._time = m3.number(t, "t", minimum=0)
        self.timeline.evaluate(self._time)
        for node in self.nodes:
            for update in node._updaters:
                update(node, self._time)
        return self

    def play(self, *actions: Action, at: float | None = None) -> Span:
        """Schedule actions one after another, starting now (the end of the timeline) or ``at`` a time."""
        from ..animation.actions import Sequence_

        return self.timeline.schedule(Sequence_(actions), at)

    def sequence(self, actions: Sequence[Action], at: float | None = None) -> Span:
        """Schedule actions one after another."""
        return self.play(*actions, at=at)

    def parallel(self, actions: Sequence[Action], at: float | None = None) -> Span:
        """Schedule actions that start together."""
        from ..animation.actions import Parallel

        return self.timeline.schedule(Parallel(actions), at)

    def stagger(self, objects: Sequence[SceneNode], action: Callable[[SceneNode], Action], delay: float = 0.1,
                at: float | None = None) -> Span:
        """Run ``action(obj)`` for each object, each starting ``delay`` seconds after the one before."""
        from ..animation.actions import Stagger

        return self.timeline.schedule(Stagger([action(o) for o in objects], delay), at)

    def film(self, shots: Sequence[Shot], at: float = 0.0) -> float:
        """Direct the camera: one :class:`Shot` after another with hard cuts. Returns the end time."""
        from ..animation.shots import film

        return film(self, shots, at)

    def wait(self, duration: float) -> Span:
        """Leave a pause."""
        from ..animation.actions import Wait

        return self.timeline.schedule(Wait(duration), None)

    def simulate(self, duration: float = 2.0, objects: Sequence[SceneNode] | None = None,
                 velocities: dict[str, VecLike] | None = None, friction: float = 0.8) -> SimulationResult:
        """Drop objects with rigid-body physics and bake the motion into the timeline (needs ``mujoco``)."""
        from ..physics.simulate import simulate

        return simulate(self, duration, objects, velocities, friction)

    def simulate_soft(self, mesh: Mesh, duration: float = 3.0, **options: Any) -> Span:
        """Move a cloth, rope or soft mesh by gravity, wind and collisions, baked into the timeline.

        Options are those of :func:`synapse3d.physics.soft.simulate_soft`, e.g. ``pins``, ``wind``, ``pressure``.
        """
        from ..physics.soft import simulate_soft

        return simulate_soft(self, mesh, duration, **options)

    # --- output ------------------------------------------------------------------------------------------

    @property
    def renderer(self) -> Any:
        """The offscreen renderer, created on first use."""
        if self._renderer is None:
            from ..render.engine import Renderer

            self._renderer = Renderer(self)
        return self._renderer

    def render_image(self, path: str | Path | None = None, time: float | None = None, realistic: bool = False,
                     quality: str | int = "good", aperture: float = 0.0, focus: Any = None, look: Any = None,
                     shutter: float = 0.0) -> np.ndarray:
        """Render the camera view to an RGB array and optionally save it.

        ``realistic`` follows light rays as they bounce: soft shadows, reflections, glass, glowing objects that give
        light. ``quality`` is ``"draft"``, ``"good"``, ``"best"`` or rays per pixel. ``aperture`` (metres, e.g. 0.02)
        blurs what is nearer or farther than ``focus`` (a node, point or distance).
        ``look`` develops the picture like film: ``"film"``, ``"clean"``, ``"warm"``, ``"cold"``, ``"dream"``, ``"noir"``,
        ``"blockbuster"`` or a :class:`Look`. ``shutter`` 0.5 blurs motion as a film camera does.
        """
        from ..render.video import render_image

        return render_image(self, path, time, realistic, quality, aperture, focus, look, shutter)

    def render_diagnostic(self, path: str | Path | None = None, time: float | None = None) -> np.ndarray:
        """Render the 2x2 contact sheet: camera, top plan, side elevation and labelled wireframe."""
        from ..inspect.contact_sheet import render_diagnostic

        return render_diagnostic(self, path, time)

    def render_video(self, path: str | Path, duration: float | None = None, start: float = 0.0,
                     progress: Callable[[int, int], None] | None = None, crf: int = 18,
                     strict: bool = False, realistic: bool = False, quality: str | int = "draft",
                     aperture: float = 0.0, focus: Any = None, look: Any = None, shutter: float = 0.0) -> Path:
        """Render to ``.mp4``, ``.webm`` or ``.gif``.

        ``duration`` defaults to the length of the timeline. ``strict=True`` runs :meth:`inspect_timeline`
        first and raises instead of rendering a scene with errors. ``realistic``, ``quality``, ``aperture``,
        ``focus``, ``look`` and ``shutter`` work as in :meth:`render_image`; each frame then takes much longer.
        """
        from ..render.video import render_video

        return render_video(self, path, duration, start, progress, crf, strict, realistic, quality, aperture, focus, look, shutter)

    def export_gltf(self, path: str | Path, animations: bool = True) -> Path:
        """Write a ``.glb`` with hierarchy, PBR materials, camera, lights and animation."""
        from ..render.gltf import export_glb

        return export_glb(self, path, animations)

    def export_mesh(self, path: str | Path, time: float | None = None) -> Path:
        """Write all geometry, merged, to ``.stl``, ``.obj`` or ``.ply``."""
        from ..render.export import export_mesh

        return export_mesh(self, path, time)
