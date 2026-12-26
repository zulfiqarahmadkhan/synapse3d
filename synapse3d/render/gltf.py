"""glTF 2.0 binary writer: hierarchy, PBR materials, textures, camera, lights and sampled animation.

trimesh writes static meshes only, so animated scenes need their own writer.
"""

from __future__ import annotations

import io
import json
import struct
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from ..core.node import SceneNode
from ..core.scene import Camera, Light
from ..geometry.mesh import Mesh
from ..materials.pbr import PBRMaterial
from .video import output_path

if TYPE_CHECKING:
    from ..core.scene import Scene

_PATHS = {"position": "translation", "rotation": "rotation", "scale": "scale"}


def _linear(c: tuple[float, float, float]) -> list[float]:
    return [round(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4, 6) for x in c]


class _Writer:
    def __init__(self) -> None:
        self.doc: dict[str, Any] = {"asset": {"version": "2.0", "generator": "synapse3d"}, "scene": 0, "nodes": [],
                                    "meshes": [], "materials": [], "accessors": [], "bufferViews": [], "buffers": []}
        self.blob = bytearray()
        self.cache: dict[Any, int] = {}
        self.extensions: set[str] = set()
        self.keep: list[Any] = []

    def view(self, data: bytes, target: int | None = None) -> int:
        self.blob += b"\0" * (-len(self.blob) % 4)
        entry = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target:
            entry["target"] = target
        self.blob += data
        self.doc["bufferViews"].append(entry)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, array: np.ndarray, target: int | None = None, bounds: bool = False) -> int:
        kinds = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}
        integer = array.dtype.kind in "iu"
        a = array.astype(np.uint32 if integer else np.float32)
        entry = {"bufferView": self.view(a.tobytes(), target), "componentType": 5125 if integer else 5126, "count": len(a),
                 "type": kinds[1 if a.ndim == 1 else a.shape[1]]}
        if bounds:
            entry["min"] = np.atleast_1d(a.min(axis=0)).tolist()
            entry["max"] = np.atleast_1d(a.max(axis=0)).tolist()
        self.doc["accessors"].append(entry)
        return len(self.doc["accessors"]) - 1

    def material(self, m: PBRMaterial, opacity: float, both: bool) -> int:
        key = ("material", m, opacity, both)
        if key in self.cache:
            return self.cache[key]
        alpha = m.opacity * opacity
        pbr: dict[str, Any] = {"baseColorFactor": [*([1, 1, 1] if m.texture else _linear(m.base_color)), round(alpha, 6)],
                               "metallicFactor": m.metallic, "roughnessFactor": m.roughness}
        if m.texture is not None:
            pbr["baseColorTexture"] = {"index": self.texture(m.texture)}
        out: dict[str, Any] = {"pbrMetallicRoughness": pbr}
        if any(m.emissive):
            out["emissiveFactor"] = _linear(m.emissive)
            if m.emissive_intensity != 1:
                self.extensions.add("KHR_materials_emissive_strength")
                out["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": m.emissive_intensity}}
        if alpha < 1:
            out["alphaMode"] = "BLEND"
        if both or alpha < 1:
            out["doubleSided"] = True
        self.doc["materials"].append(out)
        self.cache[key] = len(self.doc["materials"]) - 1
        return self.cache[key]

    def texture(self, tex: Any) -> int:
        key = ("texture", tex)
        if key not in self.cache:
            png = io.BytesIO()
            Image.fromarray(tex.image()).save(png, "PNG")
            for name in ("images", "textures", "samplers"):
                self.doc.setdefault(name, [])
            if not self.doc["samplers"]:
                self.doc["samplers"].append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
            self.doc["images"].append({"bufferView": self.view(png.getvalue()), "mimeType": "image/png"})
            self.doc["textures"].append({"source": len(self.doc["images"]) - 1, "sampler": 0})
            self.cache[key] = len(self.doc["textures"]) - 1
        return self.cache[key]

    def mesh(self, node: Mesh, opacity: float) -> int:
        g, m = node.geometry, node.material
        tile = m.texture.scale if m.texture else 1.0
        key = ("mesh", id(g), m, opacity)
        if key not in self.cache:
            geo = ("geometry", id(g), tile)
            if geo not in self.cache:
                attributes = {"POSITION": self.accessor(g.positions, 34962, True), "NORMAL": self.accessor(g.normals, 34962),
                              "TEXCOORD_0": self.accessor(g.uvs / tile, 34962)}
                if g.colors is not None:
                    c = g.colors
                    attributes["COLOR_0"] = self.accessor(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4), 34962)
                self.doc.setdefault("_prims", []).append({"attributes": attributes, "indices": self.accessor(g.faces.ravel(), 34963)})
                self.keep.append(g)  # keeps its id unique
                self.cache[geo] = len(self.doc["_prims"]) - 1
            prim = {**self.doc["_prims"][self.cache[geo]], "material": self.material(m, opacity, not g.watertight)}
            self.doc["meshes"].append({"name": node.name, "primitives": [prim]})
            self.cache[key] = len(self.doc["meshes"]) - 1
        return self.cache[key]


def export_glb(scene: Scene, path: str | Path, animations: bool = True) -> Path:
    """Write the scene to a ``.glb``. The rest pose is the scene at time 0."""
    out = output_path(path, (".glb",))
    w = _Writer()
    before = scene.time
    index: dict[int, int] = {}

    def add(node: SceneNode, opacity: float) -> int:
        opacity *= node.opacity
        entry: dict[str, Any] = {"name": node.name, "translation": node.position.tolist(), "rotation": node.quaternion.tolist(),
                                 "scale": node.scale.tolist()}
        slot = len(w.doc["nodes"])
        w.doc["nodes"].append(entry)
        index[id(node)] = slot
        if isinstance(node, Mesh):
            entry["mesh"] = w.mesh(node, round(opacity, 6))
        elif isinstance(node, Camera):
            w.doc.setdefault("cameras", []).append({"type": "perspective", "perspective": {
                "yfov": float(np.radians(node.fov)), "aspectRatio": scene.resolution[0] / scene.resolution[1],
                "znear": 0.01, "zfar": 1000.0}})
            entry["camera"] = len(w.doc["cameras"]) - 1
        elif isinstance(node, Light) and node.light != "ambient":
            w.extensions.add("KHR_lights_punctual")
            lights = w.doc.setdefault("extensions", {}).setdefault("KHR_lights_punctual", {"lights": []})["lights"]
            light: dict[str, Any] = {"type": node.light, "color": _linear(node.color), "intensity": node.intensity, "name": node.name}
            if node.light == "spot":
                light["spot"] = {"outerConeAngle": float(np.radians(node.cone)), "innerConeAngle": float(np.radians(node.cone * 0.7))}
            lights.append(light)
            entry["extensions"] = {"KHR_lights_punctual": {"light": len(lights) - 1}}
        kids = [add(c, opacity) for c in node.children if c.visible]
        if kids:
            entry["children"] = kids
        return slot

    try:
        scene.evaluate(0)
        w.doc["scenes"] = [{"nodes": [add(n, 1.0) for n in scene._root.children if n.visible]}]
        if animations and scene.duration > 0:
            _animate(scene, w, index)
    finally:
        scene.evaluate(before)

    w.doc.pop("_prims", None)
    if w.extensions:
        w.doc["extensionsUsed"] = sorted(w.extensions)
    w.blob += b"\0" * (-len(w.blob) % 4)
    w.doc["buffers"] = [{"byteLength": len(w.blob)}]
    doc = {k: v for k, v in w.doc.items() if v != []}
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    chunks = struct.pack("<II", len(text), 0x4E4F534A) + text
    if w.blob:
        chunks += struct.pack("<II", len(w.blob), 0x004E4942) + bytes(w.blob)
    out.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)
    return out


def _animate(scene: Scene, w: _Writer, index: dict[int, int]) -> None:
    count = max(2, int(np.ceil(scene.duration * scene.fps)) + 1)
    times = np.linspace(0, scene.duration, count)
    nodes = [n for n in scene.timeline.animated_nodes if id(n) in index]
    live = {id(n): n for u in scene.nodes if u._updaters for n in u.walk() if id(n) in index}
    if any({"geometry", "material"} & n._animated for n in nodes):
        warnings.warn("Changing shapes and colours are not exported; the .glb keeps the shape at time 0.", stacklevel=3)
    if any("opacity" in n._animated for n in nodes):
        warnings.warn("glTF 2.0 cannot animate opacity; fades are missing from the exported file.", stacklevel=3)
    tracks: dict[tuple[int, str], list[Any]] = {(id(n), c): [] for n in nodes for c in sorted(n._animated) if c in _PATHS}
    tracks |= {(i, c): [] for i in live for c in _PATHS}
    every = {id(n): n for n in nodes} | live
    for t in times:
        scene.evaluate(float(t))
        for (i, c), values in tracks.items():
            values.append(np.array(every[i]._get(c)))
    time_accessor = w.accessor(times, bounds=True)
    samplers, channels = [], []
    for (node_id, channel), values in tracks.items():
        a = np.array(values)
        if node_id in live and np.ptp(a, axis=0).max() < 1e-9:
            continue  # an updater that leaves this channel alone
        if channel == "rotation":  # neighbouring keys must lie on the same half of the sphere
            for i in range(1, len(a)):
                if np.dot(a[i], a[i - 1]) < 0:
                    a[i] = -a[i]
            a /= np.linalg.norm(a, axis=1)[:, None]
        samplers.append({"input": time_accessor, "output": w.accessor(a), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": index[node_id], "path": _PATHS[channel]}})
    if channels:
        w.doc["animations"] = [{"name": "timeline", "samplers": samplers, "channels": channels}]
