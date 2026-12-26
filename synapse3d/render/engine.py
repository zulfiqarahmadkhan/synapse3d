"""Offscreen PBR renderer on WebGPU (pygfx + wgpu). Needs no window or display.

Set the environment variable ``SYNAPSE3D_ADAPTER`` before the first render to choose the device: ``cpu`` for
software rendering, or part of a GPU name such as ``nvidia``.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ..core import math3d as m3
from ..core.errors import RenderBackendError
from ..core.math3d import Array
from ..geometry.mesh import Geometry, Mesh
from ..materials.pbr import PBRMaterial

if TYPE_CHECKING:
    from ..core.scene import Light, Scene

_HINT = ("Install a Vulkan driver. On headless Linux: 'apt-get install -y mesa-vulkan-drivers libvulkan1' gives the "
         "lavapipe software renderer.")
_ready = False


def list_adapters() -> list[str]:
    """Names of all devices that can render, with their type."""
    try:
        import wgpu

        return [f"{a.info['device']} ({a.info['adapter_type']}, {a.info['backend_type']})"
                for a in wgpu.gpu.enumerate_adapters_sync()]
    except Exception:
        return []


def _prepare_backend() -> Any:
    """Import pygfx, pick the adapter once, and explain what to install if there is none."""
    global _ready
    try:
        import pygfx as gfx
        import wgpu

        if not _ready:
            adapters = wgpu.gpu.enumerate_adapters_sync()
            if not adapters:
                raise RenderBackendError("No WebGPU adapter was found.", suggestion=_HINT)
            want = os.environ.get("SYNAPSE3D_ADAPTER", "").strip().lower()
            if want:
                match = [a for a in adapters if (a.info["adapter_type"] == "CPU" if want == "cpu"
                                                 else want in a.info["device"].lower())]
                if not match:
                    raise RenderBackendError(f"No adapter matches SYNAPSE3D_ADAPTER='{want}'.", adapters=list_adapters(),
                                             suggestion="Use 'cpu' or part of a listed name.")
                gfx.renderers.wgpu.select_adapter(match[0])
            _ready = True
        return gfx
    except RenderBackendError:
        raise
    except Exception as exc:
        raise RenderBackendError(f"The WebGPU backend could not start: {exc}", suggestion=_HINT) from exc


class View(NamedTuple):
    """Camera pose for one picture. ``ortho`` is the visible height in metres, or None for perspective."""

    matrix: Array
    fov: float = 40.0
    ortho: float | None = None

    def project(self, points: Array, width: int, height: int) -> tuple[Array, Array]:
        """World points to pixels, and depth in front of the camera."""
        local = (points - self.matrix[:3, 3]) @ self.matrix[:3, :3]
        depth = -local[:, 2]
        if self.ortho is not None:
            f = np.full(len(points), height / self.ortho)
        else:
            f = height / 2 / np.tan(np.radians(self.fov) / 2) / np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        return np.column_stack([width / 2 + local[:, 0] * f, height / 2 - local[:, 1] * f]), depth


def studio_color(d: Array) -> Array:
    """Soft boxes over a neutral gradient. ``d`` holds unit directions, the result is sRGB 0..1."""
    y = d[..., 1]
    base = 0.42 + 0.18 * np.clip(y, 0, 1) - 0.18 * np.clip(-y, 0, 1)
    out = np.repeat(base[..., None], 3, axis=-1) * np.array([0.98, 1.0, 1.04])
    for direction, width, tint in (((0.6, 0.7, 0.5), 0.86, (1.0, 0.98, 0.94)), ((-0.8, 0.35, 0.3), 0.92, (0.80, 0.86, 0.95)),
                                   ((-0.2, 0.5, -0.9), 0.94, (0.9, 0.92, 0.95)), ((0.35, 0.1, 1.0), 0.88, (0.92, 0.92, 0.92)), ((0.0, 1.0, 0.0), 0.90, (0.95, 0.96, 1.0))):
        glow = np.clip((d @ m3.normalize(direction) - width) / (1 - width) * 3, 0, 1)[..., None]
        out = out * (1 - glow) + np.array(tint) * glow
    return np.clip(out, 0, 1)


def sky_color(d: Array) -> Array:
    """Clear sky above a light ground."""
    y = d[..., 1][..., None]
    up = np.clip(y, 0, 1) ** 0.55
    sky = np.array([0.80, 0.88, 0.96]) * (1 - up) + np.array([0.25, 0.48, 0.85]) * up
    ground = np.array([0.50, 0.48, 0.45])
    blend = np.clip(y * 12 + 0.5, 0, 1)
    out = sky * blend + ground * (1 - blend)
    sun = np.clip((d @ m3.normalize((0.55, 0.65, 0.5)) - 0.985) / 0.015, 0, 1)[..., None]
    return np.clip(out + sun, 0, 1)


def _sun_color(name: str) -> Callable[[Array], Array]:
    from .sky import daylight, parse

    settings = parse(name)
    assert settings is not None
    image = np.clip(daylight(*settings).sky, 0, 1)
    h, w = image.shape[:2]

    def color(d: Array) -> Array:
        u = np.arctan2(d[..., 0], -d[..., 2]) / (2 * np.pi) + 0.5
        v = np.arccos(np.clip(d[..., 1], -1, 1)) / np.pi
        return np.asarray(image[np.minimum((v * h).astype(int), h - 1), (u * w).astype(int) % w])
    return color


def _panorama(path: Path) -> Callable[[Array], Array]:
    from PIL import Image

    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255
    h, w = image.shape[:2]

    def color(d: Array) -> Array:
        u = np.arctan2(d[..., 0], -d[..., 2]) / (2 * np.pi) + 0.5
        v = np.arccos(np.clip(d[..., 1], -1, 1)) / np.pi
        return image[np.minimum((v * h).astype(int), h - 1), (u * w).astype(int) % w]
    return color


def cube_faces(color: Callable[[Array], Array], size: int) -> np.ndarray:
    """Sample a direction-to-colour function into ``6 x size x size x 4`` bytes in WebGPU face order."""
    c = (np.arange(size) + 0.5) / size * 2 - 1
    t, s = np.meshgrid(c, c, indexing="ij")
    one = np.ones_like(s)
    lookups = [(one, -t, -s), (-one, -t, s), (s, one, t), (s, -one, -t), (s, -t, one), (-s, -t, -one)]
    faces = []
    for x, y, z in lookups:
        d = np.stack([-x, y, z], axis=-1)  # the shader mirrors X when it samples
        rgb = color(d / np.linalg.norm(d, axis=-1, keepdims=True))
        faces.append(np.dstack([rgb, one]))
    return np.ascontiguousarray(np.round(np.array(faces) * 255).astype(np.uint8))


class Renderer:
    """Mirrors a scene into pygfx objects and draws it. Buffers are reused between frames."""

    def __init__(self, scene: Scene) -> None:
        self.gfx = _prepare_backend()
        self.scene = scene
        self._targets: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._geometries: dict[tuple[int, float], tuple[Any, Any]] = {}
        self._textures: dict[Any, Any] = {}
        self._env = self._environment()
        self._signature: Any = None

    # --- translation to pygfx ----------------------------------------------------------------------------

    def _environment(self) -> Any:
        env = self.scene.environment
        if str(env) == "none":
            return None
        color = _sun_color(str(env)) if str(env).startswith("sun:") else studio_color if str(env) == "studio" else (
            sky_color if str(env) == "sky" else _panorama(Path(env)))
        faces = cube_faces(color, 128)
        return self.gfx.Texture(faces, dim=2, size=(128, 128, 6), generate_mipmaps=True)

    def _geometry(self, g: Geometry, tile: float) -> Any:
        """Upload a geometry. Shapes at rest are shared between objects; deformed ones belong to one object."""
        key = (id(g), tile)
        if key in self._geometries:
            return self._geometries[key][0]
        extra = {} if g.colors is None else {"colors": g.colors.astype(np.float32)}
        built = self.gfx.Geometry(positions=g.positions.astype(np.float32), normals=g.normals.astype(np.float32),
                                  indices=g.faces.astype(np.int32), texcoords=(g.uvs / tile).astype(np.float32), **extra)
        if g.base is g:
            if len(self._geometries) > 4000:  # shapes that change every frame must not pile up
                self._geometries.clear()
            self._geometries[key] = (built, g)  # keeping g alive keeps its id unique
        return built

    def _reshape(self, mesh: Mesh, obj: Any, wire: Any, tile: float) -> None:
        """Show the mesh's current shape, reusing the buffers when only the points moved."""
        g, (old, own) = mesh.geometry, self._shapes[id(mesh)]
        if g is old:
            return
        if own and g.base is old.base and g.base is not g and (g.colors is None) == (old.colors is None):
            obj.geometry.positions.set_data(g.positions.astype(np.float32))
            obj.geometry.normals.set_data(g.normals.astype(np.float32))
            if g.colors is not None and g.colors is not old.colors:
                obj.geometry.colors.set_data(g.colors.astype(np.float32))
        else:
            obj.geometry = wire.geometry = self._geometry(g, tile)
            obj.material.color_mode = "auto" if g.colors is None else "vertex"
        self._shapes[id(mesh)] = (g, g.base is not g)

    def _material(self, m: PBRMaterial, open_surface: bool) -> Any:
        gfx = self.gfx
        out = gfx.MeshStandardMaterial(color=(1, 1, 1, 1) if m.texture else (*m.base_color, 1), metalness=m.metallic,
                                       roughness=max(0.03, m.roughness), emissive=(*m.emissive, 1),
                                       emissive_intensity=m.emissive_intensity)
        if m.texture is not None:
            if m.texture not in self._textures:
                image = np.dstack([m.texture.image(), np.full((512, 512), 255, np.uint8)])
                self._textures[m.texture] = gfx.TextureMap(gfx.Texture(np.ascontiguousarray(image), dim=2, generate_mipmaps=True),
                                                           wrap="repeat", filter="linear")
            out.map = self._textures[m.texture]
        if self._env is not None:
            out.env_map = self._env
            out.env_map_intensity = 0.75 * self.scene.environment_intensity
        out.side = "both" if open_surface or m.opacity < 1 else "front"
        return out

    def _background(self) -> list[tuple[float, ...]]:
        """Background colours in pygfx order (bottom first)."""
        b = self.scene.background
        return [(*b[1], 1), (*b[0], 1)] if isinstance(b[0], tuple) else [(*b, 1)]

    def _light(self, light: Light) -> Any:
        gfx, color = self.gfx, (*light.color, 1)
        if light.light == "ambient":
            return gfx.AmbientLight(color, light.intensity)
        if light.light == "point":
            out = gfx.PointLight(color, light.intensity)
        elif light.light == "spot":
            out = gfx.SpotLight(color, light.intensity, angle=np.radians(light.cone), penumbra=0.3)
        else:
            out = gfx.DirectionalLight(color, light.intensity)
        out.cast_shadow = light.shadows
        out.shadow.cull_mode = "none"
        return out

    def _build(self) -> None:
        """Recreate the pygfx scene when objects, materials or lights were added, removed or swapped."""
        meshes = [n for n in self.scene.nodes if isinstance(n, Mesh)]
        lights = self.scene.lights
        signature = ([(id(m), m.material.texture, m.material.opacity < 1, m.cast_shadow, m.receive_shadow) for m in meshes],
                     [(id(x), x.light, x.shadows, x.cone) for x in lights])
        if signature == self._signature:
            return
        gfx = self.gfx
        self._world = gfx.Scene()
        self._sky = gfx.BackgroundMaterial(*self._background())
        self._world.add(gfx.Background(None, self._sky))
        self._wire = gfx.Scene()
        self._wire.add(gfx.Background(None, gfx.BackgroundMaterial((0.055, 0.075, 0.12, 1))))
        self._pairs = []
        self._matrices: dict[int, Array] = {}
        self._shapes: dict[int, tuple[Geometry, bool]] = {}
        self._looks: dict[int, PBRMaterial] = {}
        for i, mesh in enumerate(meshes):
            tile = mesh.material.texture.scale if mesh.material.texture else 1.0
            shape = mesh.geometry
            geometry = self._geometry(shape, tile)
            obj = gfx.Mesh(geometry, self._material(mesh.material, not shape.watertight))
            if shape.colors is not None:
                obj.material.color_mode = "vertex"
            self._shapes[id(mesh)], self._looks[id(mesh)] = (shape, shape.base is not shape), mesh.material
            obj.cast_shadow = mesh.cast_shadow and mesh.material.opacity > 0.5 and mesh.kind != "plane"
            obj.receive_shadow = mesh.receive_shadow
            rgb = PBRMaterial.hue(i, max(6, len(meshes))).base_color
            wire = gfx.Mesh(geometry, gfx.MeshBasicMaterial(color=(*rgb, 1), wireframe=True, wireframe_thickness=0.7))
            self._world.add(obj)
            if mesh.kind != "plane":
                self._wire.add(wire)
            self._pairs.append((mesh, obj, wire))
        self._lights = [(x, self._light(x)) for x in lights]
        for _, obj in self._lights:
            self._world.add(obj)
            if hasattr(obj, "target"):
                self._world.add(obj.target)
        if not lights:  # keep an unlit scene readable
            self._world.add(gfx.AmbientLight((1, 1, 1, 1), 1.0))
        self._signature = signature

    def _sync(self, wireframe: bool = False) -> None:
        """Copy transforms, opacity, sky and light levels for the current time."""
        self._build()
        self._sky.set_colors(*self._background())
        for mesh, obj, wire in self._pairs:
            alpha, shown, node = mesh.material.opacity, True, mesh
            while node is not None:
                alpha, shown, node = alpha * node.opacity, shown and node.visible, node._parent  # type: ignore[assignment]
            obj.visible = shown and alpha > 0.002
            wire.visible = shown
            if not shown:
                continue
            matrix = mesh.world_matrix
            target = wire if wireframe else obj
            if not np.array_equal(self._matrices.get(id(target)), matrix):  # most objects stand still
                target.local.matrix = self._matrices[id(target)] = matrix
            self._reshape(mesh, obj, wire, mesh.material.texture.scale if mesh.material.texture else 1.0)
            if mesh.material is not self._looks[id(mesh)]:  # animated colours and finishes
                m = self._looks[id(mesh)] = mesh.material
                obj.material.color = (1, 1, 1, 1) if m.texture else (*m.base_color, 1)
                obj.material.emissive, obj.material.emissive_intensity = (*m.emissive, 1), m.emissive_intensity
                obj.material.metalness, obj.material.roughness = m.metallic, max(0.03, m.roughness)
            if self._env is not None:
                obj.material.env_map_intensity = 0.75 * self.scene.environment_intensity
            if obj.material.opacity != alpha:
                obj.material.opacity = alpha
            mode = "blend" if alpha < 0.999 else "auto"
            if obj.material.alpha_mode != mode:
                obj.material.alpha_mode = mode
        solid = [m.bounds for m, o, _ in self._pairs if o.cast_shadow and o.visible]
        if solid:
            lo, hi = np.array([b.min for b in solid]).min(axis=0), np.array([b.max for b in solid]).max(axis=0)
        else:
            lo, hi = -np.ones(3), np.ones(3)
        center, radius = (lo + hi) / 2, max(0.05, float(np.linalg.norm(hi - lo)) / 2)
        receivers = [m.bounds.corners for m, _, _ in self._pairs if m.receive_shadow]
        corners = np.vstack(receivers) if receivers else None
        for light, obj in self._lights:
            obj.color, obj.intensity = (*light.color, 1), light.intensity
            if light.light == "ambient":
                continue
            # with nothing to draw into it the shadow map stays blank, which would darken everything
            obj.cast_shadow = light.shadows and any(o.cast_shadow and o.visible for _, o, _ in self._pairs)
            if light.light == "directional":  # fit the shadow volume to the objects for sharp, stable shadows
                obj.local.position = center - light.forward * radius * 2
                obj.target.local.position = center
                cam = obj.shadow.camera
                cam.width = cam.height = radius * 2.1
                reach = radius * 4  # deep enough to hit every surface that can receive a shadow
                if corners is not None:
                    reach = max(reach, float(((corners - center) @ light.forward).max()) + radius * 2.1)
                cam.depth_range = (0, reach)
                obj.shadow.bias = 0.008 * radius / reach
            else:
                obj.local.position = light.world_position
                if light.light == "spot":
                    obj.target.local.position = light.world_position + light.forward
                obj.shadow.bias = 0.001

    # --- drawing -----------------------------------------------------------------------------------------

    def camera_view(self) -> View:
        """The scene camera at the current time."""
        cam = self.scene.camera
        return View(m3.compose(cam.world_position, cam.world_quaternion, np.ones(3)), cam.fov)

    def draw(self, view: View, width: int, height: int, wireframe: bool = False) -> np.ndarray:
        """Render one picture and return ``height x width x 3`` bytes."""
        gfx = self.gfx
        try:
            self._sync(wireframe)
            if (width, height) not in self._targets:
                from rendercanvas.offscreen import RenderCanvas

                canvas = RenderCanvas(size=(width, height), pixel_ratio=1)
                self._targets[width, height] = (canvas, gfx.renderers.WgpuRenderer(canvas, pixel_ratio=2))
            canvas, renderer = self._targets[width, height]
            if view.ortho is not None:
                cam = gfx.OrthographicCamera(view.ortho * width / height, view.ortho, depth_range=(0.001, 1000))
            else:
                # pygfx applies fov to the mean of width and height; ours is the vertical angle, as in glTF
                mean = np.tan(np.radians(view.fov) / 2) * (1 + width / height) / 2
                cam = gfx.PerspectiveCamera(float(np.degrees(2 * np.arctan(mean))), width / height, depth_range=self.scene.camera.clip)
            cam.local.matrix = view.matrix
            canvas.request_draw(lambda: renderer.render(self._wire if wireframe else self._world, cam))
            image = np.asarray(canvas.draw())
        except RenderBackendError:
            raise
        except Exception as exc:
            raise RenderBackendError(f"Rendering failed: {exc}", suggestion="Try SYNAPSE3D_ADAPTER=cpu, or update the GPU driver. "
                                     + _HINT) from exc
        return np.ascontiguousarray(image[..., :3])
