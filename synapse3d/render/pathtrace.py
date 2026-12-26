"""Realistic pictures: a path tracer that runs on the graphics card.

It draws daylight, fog with beams of light, skin and wax, soft shadows, light bouncing between objects, true reflections, glass that bends light, glowing objects
that light their surroundings, and depth of field.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

from ..core import math3d as m3
from ..core.errors import InvalidParameterError, RenderBackendError
from ..core.math3d import Array
from ..core.node import SceneNode
from ..geometry.bvh import BVH, build
from ..geometry.mesh import Geometry, Mesh
from .engine import _panorama, _prepare_backend, sky_color, studio_color
from .grade import Look
from .sky import daylight, parse

if TYPE_CHECKING:
    from ..core.scene import Scene

Quality = Literal["draft", "good", "best"]
SAMPLES: dict[str, int] = {"draft": 24, "good": 128, "best": 1024}
_TRI = np.dtype([("p", "<f4", (3, 4)), ("n", "<f4", (3, 4)), ("tint", "<u4", 3), ("pad", "<u4")])
_NODE = np.dtype([("lo", "<f4", 3), ("first", "<u4"), ("hi", "<f4", 3), ("count", "<u4")])
_INST = np.dtype([("a", "<f4", (3, 4)), ("b", "<f4", (3, 4)), ("info", "<u4", 4)])


def linear(c: Any) -> Array:
    """sRGB to linear light."""
    a = np.asarray(c, dtype=np.float64)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


class _Part(NamedTuple):
    """Triangles of one shape in its own space, with the tree that finds them."""

    tris: np.ndarray
    nodes: np.ndarray
    lo: Array
    hi: Array


def _prepare(g: Geometry) -> _Part | None:
    """Triangles and tree of a shape. Kept with the shape, so objects that only move cost nothing."""
    ready: _Part | None = g.__dict__.get("_traced")
    if ready is not None:
        return ready
    f = g.faces
    p = g.positions[f]
    flat = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    f = f[flat > 1e-16]
    if not len(f):
        return None
    tri = np.zeros(len(f), dtype=_TRI)
    tri["p"][..., :3], tri["n"][..., :3] = g.positions[f], g.normals[f]
    tri["p"][..., 3], tri["n"][..., 3] = g.uvs[f][..., 0], g.uvs[f][..., 1]
    if g.colors is not None:
        c = np.round(np.clip(g.colors, 0, 1) * 255).astype(np.uint32)
        tri["tint"] = (c[:, 0] | c[:, 1] << 8 | c[:, 2] << 16 | 255 << 24)[f]
    tree = build(g.positions[f])
    nodes = _nodes(tree)
    ready = _Part(tri[tree.order], nodes, tree.lo[0], tree.hi[0])
    g.__dict__["_traced"] = ready
    return ready


def _nodes(tree: BVH) -> np.ndarray:
    nodes = np.zeros(len(tree.lo), dtype=_NODE)
    nodes["lo"], nodes["hi"], nodes["first"], nodes["count"] = tree.lo, tree.hi, tree.first, tree.size
    return nodes


class Lens(NamedTuple):
    """Camera lens: ``aperture`` is the f-stop-like blur radius in metres; ``focus`` a node, a point or a distance."""

    aperture: float = 0.0
    focus: Any = None


@lru_cache(maxsize=4)
def _sky_map(kind: str) -> np.ndarray:
    h, w = 256, 512
    v, u = np.meshgrid((np.arange(h) + 0.5) / h * np.pi, ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi, indexing="ij")
    d = np.stack([np.sin(v) * np.sin(u), np.cos(v), -np.sin(v) * np.cos(u)], axis=-1)
    settings = parse(kind)
    if settings is not None:
        sky = daylight(*settings).sky
        return np.dstack([2 * sky, np.ones(sky.shape[:2])]).astype(np.float16)  # doubled: see the 0.5 in _draw
    if kind == "none":
        return np.zeros((h, w, 4), dtype=np.float16)
    color = studio_color if kind == "studio" else sky_color if kind == "sky" else _panorama(Path(kind))
    return np.dstack([color(d), np.ones((h, w))]).astype(np.float16)  # read as linear, like the fast renderer does


class PathTracer:
    """Keeps the compiled programs and buffers between pictures."""

    def __init__(self) -> None:
        gfx = _prepare_backend()
        import wgpu

        self.wgpu = wgpu
        self.device = gfx.renderers.wgpu.get_shared().device
        here = Path(__file__).parent
        try:
            self.trace = self._pipeline((here / "trace.wgsl").read_text(encoding="utf8"))
            self.clean = self._pipeline((here / "denoise.wgsl").read_text(encoding="utf8"))
        except Exception as exc:
            raise RenderBackendError(f"The path tracer could not start: {exc}",
                                     suggestion="Update the graphics driver, or use the normal renderer.") from exc
        self.sampler = self.device.create_sampler(address_mode_u="repeat", address_mode_v="repeat", mag_filter="linear",
                                                  min_filter="linear", mipmap_filter="linear")
        self._textures: dict[Any, Any] = {}
        self._shapes: tuple[Any, ...] = ((), None, None, [], 0)  # shapes on the card now, their buffers and offsets

    def _pipeline(self, code: str) -> Any:
        return self.device.create_compute_pipeline(layout="auto", compute={
            "module": self.device.create_shader_module(code=code), "entry_point": "main"})

    def _buffer(self, data: np.ndarray, uniform: bool = False, copy: bool = False) -> Any:
        use = self.wgpu.BufferUsage
        raw = np.ascontiguousarray(data).tobytes()
        limit = self.device.limits["max-storage-buffer-binding-size"]
        if len(raw) > limit:
            raise RenderBackendError("The scene is too large for the path tracer.", megabytes=len(raw) / 1e6,
                                     suggestion="Reduce triangles with mesh.simplify(), or use the normal renderer.")
        return self.device.create_buffer_with_data(data=raw or bytes(256), usage=use.UNIFORM | use.COPY_DST if uniform else use.STORAGE | use.COPY_DST if copy else use.STORAGE)

    def _texture(self, key: Any, layers: np.ndarray, kind: str, mipmaps: bool) -> Any:
        if key not in self._textures:
            if len(self._textures) > 12:
                self._textures.clear()
            n, h, w = layers.shape[:3]
            levels = [layers]
            while mipmaps and levels[-1].shape[1] > 1:
                a = levels[-1].astype(np.float64)
                levels.append(((a[:, ::2, ::2] + a[:, 1::2, ::2] + a[:, ::2, 1::2] + a[:, 1::2, 1::2]) / 4).astype(layers.dtype))
            use = self.wgpu.TextureUsage
            t = self.device.create_texture(size=(w, h, n), format=kind, usage=use.TEXTURE_BINDING | use.COPY_DST, mip_level_count=len(levels))
            for i, a in enumerate(levels):
                self.device.queue.write_texture({"texture": t, "mip_level": i}, np.ascontiguousarray(a),
                                                {"bytes_per_row": a.shape[2] * a.shape[3] * a.dtype.itemsize, "rows_per_image": a.shape[1]},
                                                (a.shape[2], a.shape[1], n))
            self._textures[key] = t
        return self._textures[key]

    # --- scene to buffers --------------------------------------------------------------------------------

    def _collect(self, scene: Scene) -> dict[str, Any]:
        parts: list[_Part] = []
        index: dict[int, int] = {}
        shapes: list[Geometry] = []
        placed: list[tuple[int, Array, int, float]] = []  # part, matrix, material, glow
        materials: list[list[float]] = []
        pictures: list[Any] = []
        for mesh in scene.nodes:
            if not isinstance(mesh, Mesh):
                continue
            alpha, shown, node = mesh.material.opacity, True, mesh
            while node is not None:
                alpha, shown, node = alpha * node.opacity, shown and node.visible, node._parent  # type: ignore[assignment]
            matrix = mesh.world_matrix
            if not shown or alpha < 0.002 or abs(np.linalg.det(matrix[:3, :3])) < 1e-24:
                continue
            g, m = mesh.geometry, mesh.material
            if id(g) not in index:
                part = _prepare(g)
                if part is None:
                    continue
                index[id(g)] = len(parts)
                parts.append(part)
                shapes.append(g)
            layer, tile = -1, 1.0
            if m.texture is not None:
                if m.texture not in pictures:
                    pictures.append(m.texture)
                layer, tile = pictures.index(m.texture), m.texture.scale
            glass = m.ior if m.ior is not None and m.opacity < 1 else 0.0
            fade = alpha / m.opacity if glass and m.opacity > 0 else alpha
            color = np.ones(3) if g.colors is not None or m.texture is not None else linear(m.base_color)
            glow = linear(m.emissive) * m.emissive_intensity
            spread = np.maximum(linear(m.scatter_color), 0.02) * m.scatter
            placed.append((index[id(g)], matrix, len(materials), float(glow.max())))
            materials.append([*color, fade, *glow, 0, m.metallic, m.roughness, glass if fade > 0.999 else 0.0, layer,
                              m.coat, m.sheen, m.subsurface, m.bump, *spread, m.wet, mesh.kind == "fur", max(m.coat_roughness, 0.03), tile, 0])
        mats = np.array(materials or [[0] * 24], dtype=np.float32)
        insts, top = np.zeros(max(1, len(placed)), dtype=_INST), np.zeros(1, dtype=_NODE)
        glows = [np.zeros((0, 4), dtype=np.float32)]
        area = 0.0
        node_buffer = tri_buffer = None
        if placed:
            # upper tree: boxes around the objects
            boxes = np.zeros((len(placed), 3, 3))
            for i, (k, matrix, _, _) in enumerate(placed):
                lo, hi = parts[k].lo, parts[k].hi
                c, h = matrix[:3, :3] @ ((lo + hi) / 2) + matrix[:3, 3], np.abs(matrix[:3, :3]) @ ((hi - lo) / 2)
                boxes[i, 0], boxes[i, 1:] = c - h, c + h
            tree = build(boxes, leaf=1)
            room = 2 * len(placed) + 64  # the lower trees start here and stay put while only the objects move
            old = self._shapes
            if len(old[0]) == len(shapes) and all(x is y for x, y in zip(old[0], shapes, strict=True)) and old[4] >= len(tree.lo):
                _, node_buffer, tri_buffer, offsets, _ = old
            else:
                offsets, chunks, n, t = [], [np.zeros(room, dtype=_NODE)], room, 0
                for part in parts:
                    x = part.nodes.copy()
                    x["first"] += np.where(x["count"] > 0, t, n).astype(np.uint32)
                    chunks.append(x)
                    offsets.append((n, t))
                    n, t = n + len(x), t + len(part.tris)
                node_buffer = self._buffer(np.concatenate(chunks), copy=True)
                tri_buffer = self._buffer(np.concatenate([p.tris for p in parts]))
                self._shapes = (shapes, node_buffer, tri_buffer, offsets, room)
            top = _nodes(tree)
            for i, j in enumerate(tree.order.tolist()):
                k, matrix, material, glow_ = placed[j]
                insts[i]["a"], insts[i]["b"] = np.linalg.inv(matrix)[:3], matrix[:3]
                insts[i]["info"] = (offsets[k][0], material, 1 if np.linalg.det(matrix[:3, :3]) > 0 else 0xFFFFFFFF, 0)
                if glow_ > 0.3:
                    q = parts[k].tris["p"][..., :3] @ matrix[:3, :3].T
                    sizes = np.cumsum(np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / 2)
                    glows.append(np.column_stack([area + sizes, offsets[k][1] + np.arange(len(q)), np.full(len(q), i), np.zeros(len(q))]).astype(np.float32))
                    area += float(sizes[-1])
            self.device.queue.write_buffer(node_buffer, 0, top.tobytes())
        glow = np.concatenate(glows)
        lights: list[list[float]] = []
        ambient = np.zeros(3)
        for lamp in scene.lights:
            visible, n_ = True, lamp
            while n_ is not None:
                visible, n_ = visible and n_.visible, n_._parent  # type: ignore[assignment]
            if not visible:
                continue
            power = linear(lamp.color) * lamp.intensity
            if lamp.light == "ambient":
                ambient += power / np.pi
                continue
            kind = {"directional": 0, "point": 1, "spot": 2}[lamp.light]
            size = np.tan(np.radians(lamp.softness)) if kind == 0 else lamp.radius
            lights.append([*lamp.world_position, kind, *lamp.forward, np.radians(lamp.cone), *power, size])
        env = str(scene.environment)
        if not scene.lights:  # keep an unlit scene readable, like the fast renderer does
            ambient += 1 / np.pi
        images = np.array([np.dstack([t.image(), np.round(t.height() * 255).astype(np.uint8)]) for t in pictures] or [np.full((512, 512, 4), 255, np.uint8)])
        return {"tris": tri_buffer or self._buffer(np.zeros(0)), "nodes": node_buffer or self._buffer(np.zeros(0)), "mats": mats, "glow": glow,
                "insts": insts, "count": len(placed), "lights": np.array(lights or [[0] * 12], dtype=np.float32),
                "light_count": len(lights), "ambient": ambient, "env": env, "area": area,
                "pictures": self._texture(tuple(pictures), images, "rgba8unorm-srgb", True),
                "sky": self._texture(env, _sky_map(env)[None], "rgba16float", False)}

    # --- drawing -----------------------------------------------------------------------------------------

    def draw(self, scene: Scene, width: int, height: int, samples: int = 128, bounces: int = 6, lens: Lens = Lens(),
             denoise: bool = True, seed: int = 0, look: Look | None = None, shutter: float = 0.0) -> np.ndarray:
        """Render the camera view at the scene's current time as ``height x width x 3`` bytes.

        ``shutter`` is the share of the frame time during which light is collected; the scene is moved to do so.
        """
        try:
            light = self._draw(scene, width, height, samples, bounces, lens, denoise, seed, shutter)
            return _to_srgb(light) if look is None else look.develop(light, round(scene.time * scene.fps))
        except (RenderBackendError, InvalidParameterError):
            raise
        except Exception as exc:
            raise RenderBackendError(f"Path tracing failed: {exc}", suggestion="Use fewer samples or a smaller picture, or update "
                                     "the graphics driver.") from exc

    def _params(self, scene: Scene, s: dict[str, Any], lens: Lens) -> np.ndarray:
        cam = scene.camera
        focus = lens.focus
        if focus is None:
            distance = 1.0
        elif np.isscalar(focus):
            distance = m3.number(focus, "focus", above=0)
        else:
            point = np.asarray(focus.center if isinstance(focus, SceneNode) else m3.vec(focus, 3, "focus"))
            distance = max(0.01, float((point - cam.world_position) @ cam.forward))
        params = np.zeros(1, dtype=[("camera", "<f4", (4, 4)), ("size", "<u4", 4), *((k, "<f4", 4) for k in ("lens", "top", "bottom", "ambient")),
                                    ("window", "<u4", 4), *((k, "<f4", 4) for k in ("fog", "mist", "sun", "sun_color")), ("more", "<u4", 4)])
        params["camera"] = m3.compose(cam.world_position, cam.world_quaternion, np.ones(3)).T
        b = scene.background
        top, bottom = (b if isinstance(b[0], tuple) else (b, b))
        # the factor 0.5 makes the surroundings look as bright as in the fast renderer
        params["lens"] = (np.tan(np.radians(cam.fov) / 2), lens.aperture if focus is not None else 0.0, distance, 0.5 * scene.environment_intensity)
        params["top"], params["bottom"] = (*linear(top), s["light_count"]), (*linear(bottom), len(s["glow"]))
        params["ambient"] = (*s["ambient"], s["area"])
        settings = parse(str(scene.environment))
        params["sun"] = (0, 1, 0, 2)
        if settings is not None:
            day = daylight(*settings)
            disc = day.sun / max(float(day.sun.max()), 1e-6) * 40 * min(1.0, float(day.sun.max()))
            params["sun"], params["sun_color"] = (*day.toward, np.cos(np.radians(0.4))), (*disc, 0)
        fog = scene.fog or (0.0, None, (1.0, 1.0, 1.0), 0.0)
        params["fog"] = (fog[0], 1 / fog[1] if fog[1] else 0.0, fog[3], 400.0)
        params["mist"] = (*linear(fog[2]), settings is not None)
        return params

    def _draw(self, scene: Scene, width: int, height: int, samples: int, bounces: int, lens: Lens, denoise: bool, seed: int,
              shutter: float) -> np.ndarray:
        use = self.wgpu.BufferUsage
        pixels = width * height
        second = (pixels + 15) // 16 * 16  # the fog picture starts at a multiple of 256 bytes
        image = self.device.create_buffer(size=2 * second * 16, usage=use.STORAGE | use.COPY_SRC)
        guide = self.device.create_buffer(size=pixels * 32, usage=use.STORAGE | use.COPY_SRC)
        moments = min(samples, 12) if shutter > 0 else 1
        now, done, misty = scene.time, 0, False
        rows = 256  # short jobs keep the desktop responsive and stay clear of the driver's time limit
        try:
            for k in range(moments):
                if moments > 1:
                    scene.evaluate(now + shutter / scene.fps * (k + 0.5) / moments)
                s = self._collect(scene)
                params = self._params(scene, s, lens)
                misty = misty or scene.fog is not None
                uniform = self.device.create_buffer(size=params.nbytes, usage=use.UNIFORM | use.COPY_DST)
                buffers = {0: uniform, 1: s["nodes"], 2: s["tris"], **{i: self._buffer(s[n]) for i, n in ((3, "mats"), (4, "lights"), (5, "glow"), (11, "insts"))},
                           6: image, 7: guide}
                entries: list[dict[str, Any]] = [{"binding": i, "resource": {"buffer": x, "offset": 0, "size": x.size}} for i, x in buffers.items()]
                entries += [{"binding": 8, "resource": s["sky"].create_view()},
                            {"binding": 9, "resource": s["pictures"].create_view(dimension="2d-array")}, {"binding": 10, "resource": self.sampler}]
                group = self.device.create_bind_group(layout=self.trace.get_bind_group_layout(0), entries=entries)
                params["more"] = (second, 0, 0, 0)
                last = samples * (k + 1) // moments
                for i in range(done, last):
                    for first in range(0, height, rows):
                        params["size"], params["window"] = (width, height, i, bounces), (first, min(rows, height - first), seed, s["count"])
                        self.device.queue.write_buffer(uniform, 0, params.tobytes())
                        self._run(self.trace, group, width, min(rows, height - first))
                    if i % 16 == 15:
                        self.device.queue.read_buffer(image, 0, 16)  # wait, so work cannot pile up
                done = last
        finally:
            if moments > 1:
                scene.evaluate(now)
        light = self._denoise(image, guide, width, height, samples) if denoise else self._read(image).reshape(-1, 4)[:pixels, :3] / samples
        if misty:
            light = light + (self._clear_haze(image, second, guide, width, height, samples) if denoise else
                             self._read(image).reshape(-1, 4)[second:second + pixels, :3] / samples)
        return np.asarray(light).reshape(height, width, 3)

    def _clear_haze(self, image: Any, second: int, guide: Any, width: int, height: int, samples: int) -> np.ndarray:
        """Smooth the light in the fog, keeping only edges where the depth jumps."""
        depth = self._read(guide).reshape(-1, 2, 4)[:, 0, 3] / samples
        flat = np.zeros((width * height, 2, 4), dtype=np.float32)
        flat[:, 0] = np.column_stack([np.zeros((len(depth), 2)), np.ones(len(depth)), 1 + 0.12 * np.log1p(np.minimum(depth, 200))]) * samples
        flat[:, 1] = samples
        return self._denoise(image, self._buffer(flat), width, height, samples, second * 16, surface=False)

    def _run(self, pipeline: Any, group: Any, width: int, height: int) -> None:
        encoder = self.device.create_command_encoder()
        job = encoder.begin_compute_pass()
        job.set_pipeline(pipeline)
        job.set_bind_group(0, group)
        job.dispatch_workgroups((width + 7) // 8, (height + 7) // 8)
        job.end()
        self.device.queue.submit([encoder.finish()])

    def _denoise(self, image: Any, guide: Any, width: int, height: int, samples: int, start: int = 0, surface: bool = True) -> np.ndarray:
        use = self.wgpu.BufferUsage
        size = width * height * 16
        source = image
        other = [self.device.create_buffer(size=size, usage=use.STORAGE | use.COPY_SRC) for _ in range(2)]
        for i in range(5):
            target = other[i % 2]
            params = np.zeros(1, dtype=[("size", "<u4", 4), ("tune", "<f4", 4)])
            params["size"], params["tune"] = (width, height, 1 << i, i), (samples, 3.0, 0, 0)
            buffers = [self._buffer(params, True), source, guide, target]
            group = self.device.create_bind_group(layout=self.clean.get_bind_group_layout(0), entries=[
                {"binding": k, "resource": {"buffer": x, "offset": start if x is image else 0, "size": size if x is image else x.size}}
                for k, x in enumerate(buffers)])
            self._run(self.clean, group, width, height)
            source = target
        light = self._read(source).reshape(-1, 4)[:, :3]
        if not surface:
            return light
        return light * np.maximum(self._read(guide).reshape(-1, 2, 4)[:, 1, :3] / samples, 0.02)  # put the surface colour back

    def _read(self, buffer: Any) -> np.ndarray:
        return np.frombuffer(self.device.queue.read_buffer(buffer), dtype=np.float32)


def _to_srgb(light: np.ndarray) -> np.ndarray:
    """Linear light to sRGB bytes. Values above 0.8 roll off softly instead of clipping."""
    x = np.maximum(light, 0)
    x = np.where(x > 0.8, 0.8 + 0.2 * (1 - np.exp(-(x - 0.8) / 0.2 * 0.6)), x)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055)
    return np.ascontiguousarray(np.round(np.clip(y, 0, 1) * 255).astype(np.uint8))


@lru_cache(maxsize=1)
def tracer() -> PathTracer:
    """The shared path tracer, created on first use."""
    return PathTracer()


def count_samples(quality: str | int) -> int:
    """Rays per pixel for a quality name or number."""
    if isinstance(quality, str):
        if quality not in SAMPLES:
            raise InvalidParameterError(f"Unknown quality '{quality}'.", suggestion=f"Use one of {list(SAMPLES)} or a number of samples.")
        return SAMPLES[quality]
    return int(m3.number(quality, "quality", minimum=1, maximum=100_000))
