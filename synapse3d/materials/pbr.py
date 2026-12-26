"""Physically based materials and procedural textures."""

from __future__ import annotations

import colorsys
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import ImageColor
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..core.errors import InvalidParameterError

RGB = tuple[float, float, float]
TextureKind = Literal["wood", "brushed", "noise", "checker", "grid", "marble", "brick", "tiles", "planks", "concrete", "asphalt", "fabric",
                      "leather", "bark", "plaster"]


def parse_color(value: Any) -> RGB:
    """Turn ``"#3b82f6"``, ``"tomato"`` or an ``(r, g, b)`` tuple in 0..1 into sRGB floats."""
    if isinstance(value, str):
        try:
            red, green, blue = ImageColor.getrgb(value)[:3]
        except ValueError as exc:
            raise InvalidParameterError(f"Unknown colour {value!r}.",
                                        suggestion="Use '#rrggbb', a CSS colour name or an (r, g, b) tuple in 0..1.") from exc
        return red / 255, green / 255, blue / 255
    try:
        r, g, b = (float(c) for c in value)
    except (TypeError, ValueError) as exc:
        raise InvalidParameterError(f"Unknown colour {value!r}.",
                                    suggestion="Use '#rrggbb', a CSS colour name or an (r, g, b) tuple in 0..1.") from exc
    if not all(0 <= c <= 1 for c in (r, g, b)):
        raise InvalidParameterError(f"Colour components must be in 0..1, got {value!r}.",
                                    suggestion="Divide 0..255 values by 255.")
    return r, g, b


class Texture(BaseModel):
    """Procedural, tileable colour texture. ``scale`` is the tile size in metres."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: TextureKind
    color_a: RGB
    color_b: RGB
    scale: float = Field(1.0, gt=0)
    seed: int = 0

    @field_validator("color_a", "color_b", mode="before")
    @classmethod
    def _color(cls, value: Any) -> RGB:
        return parse_color(value)

    def image(self, size: int = 512) -> NDArray[np.uint8]:
        """Render the tile as ``size x size x 3`` sRGB bytes."""
        return _texture_image(self, size)

    def height(self, size: int = 512) -> NDArray[np.float64]:
        """Height of the surface in 0..1, used by ``bump`` and ``wet``."""
        return _texture_values(self.kind, self.seed, size)[1]


class PBRMaterial(BaseModel):
    """Metallic-roughness material, the same model glTF 2.0 uses. Colours are sRGB."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_color: RGB = (0.72, 0.74, 0.78)
    metallic: float = Field(0.0, ge=0, le=1)
    roughness: float = Field(0.6, ge=0, le=1)
    opacity: float = Field(1.0, ge=0, le=1)
    emissive: RGB = (0.0, 0.0, 0.0)
    emissive_intensity: float = Field(1.0, ge=0)
    texture: Texture | None = None
    ior: float | None = Field(None, ge=1, le=3)  # bends light in realistic renders when opacity is below 1
    # the fields below show in realistic renders only
    coat: float = Field(0.0, ge=0, le=1)  # clear varnish on top
    coat_roughness: float = Field(0.04, ge=0, le=1)
    sheen: float = Field(0.0, ge=0, le=1)  # soft bright rim of velvet, plush and dust
    subsurface: float = Field(0.0, ge=0, le=1)  # light that enters, spreads and leaves again: skin, wax, leaves
    scatter: float = Field(0.01, gt=0, le=10)  # how far it spreads, in metres
    scatter_color: RGB = (1.0, 0.55, 0.45)  # which colours spread farthest
    bump: float = Field(0.0, ge=0, le=1)  # depth of the texture's relief in metres
    wet: float = Field(0.0, ge=0, le=1)  # share of the relief filled with water: 0.5 gives puddles

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as exc:
            problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            raise InvalidParameterError("Invalid material: " + "; ".join(problems),
                                        suggestion=f"Valid fields: {list(type(self).model_fields)}.") from exc

    @field_validator("base_color", "emissive", "scatter_color", mode="before")
    @classmethod
    def _color(cls, value: Any) -> RGB:
        return parse_color(value)

    def with_(self, **changes: Any) -> PBRMaterial:
        """Copy with some fields changed."""
        return PBRMaterial(**{**{k: getattr(self, k) for k in type(self).model_fields}, **changes})

    @classmethod
    def matte(cls, color: Any = "#b8bcc6") -> PBRMaterial:
        """Chalky, no highlights."""
        return cls(base_color=color, roughness=0.95)

    @classmethod
    def plastic(cls, color: Any = "#e5e7eb") -> PBRMaterial:
        """Smooth plastic."""
        return cls(base_color=color, roughness=0.35)

    @classmethod
    def ceramic(cls, color: Any = "#f8fafc") -> PBRMaterial:
        """Glazed ceramic."""
        return cls(base_color=color, roughness=0.15)

    @classmethod
    def rubber(cls, color: Any = "#26282c") -> PBRMaterial:
        """Dark, soft rubber."""
        return cls(base_color=color, roughness=0.85)

    @classmethod
    def glass(cls, color: Any = "#dbeafe", opacity: float = 0.25) -> PBRMaterial:
        """Clear glass. Realistic renders bend light through it; the fast renderer draws it see-through."""
        return cls(base_color=color, roughness=0.03, opacity=opacity, ior=1.5)

    @classmethod
    def glow(cls, color: Any = "#fde68a", intensity: float = 1.0) -> PBRMaterial:
        """Self-lit surface. It does not light other objects; add a PointLight for that."""
        return cls(base_color=color, emissive=color, emissive_intensity=intensity)

    @classmethod
    def metal(cls, kind: str = "steel") -> PBRMaterial:
        """One of steel, brushed_steel, aluminum, gold, copper, brass, iron, chrome."""
        presets: dict[str, tuple[str, float]] = {
            "steel": ("#b4b8bd", 0.3), "brushed_steel": ("#b4b8bd", 0.4), "aluminum": ("#d6d9dc", 0.35),
            "gold": ("#ffcf66", 0.25), "copper": ("#eda184", 0.3), "brass": ("#e3c878", 0.3),
            "iron": ("#77797c", 0.55), "chrome": ("#e3e6e8", 0.06)}
        color, rough = _preset("metal", kind, presets)
        texture = Texture(kind="brushed", color_a=parse_color("#a4a8ad"), color_b=parse_color("#c3c7cb"), scale=0.4) if kind == "brushed_steel" else None
        return cls(base_color=color, metallic=1.0, roughness=rough, texture=texture)

    @classmethod
    def wood(cls, kind: str = "oak", scale: float = 0.8) -> PBRMaterial:
        """One of oak, walnut, pine, birch, cherry, ebony. Grain runs along the object's X axis."""
        presets = {"oak": ("#c69a63", "#9a6d3a"), "walnut": ("#7a5236", "#4a2f1d"), "pine": ("#e2c08a", "#c2935a"),
                   "birch": ("#ead7b5", "#d3b98c"), "cherry": ("#a85f3d", "#7c3f26"), "ebony": ("#3a2f2a", "#1d1714")}
        a, b = _preset("wood", kind, presets)
        return cls(base_color=a, roughness=0.55, texture=Texture(kind="wood", color_a=a, color_b=b, scale=scale))

    @classmethod
    def marble(cls, color: Any = "#f1f1ef", vein: Any = "#8d9096", scale: float = 1.5) -> PBRMaterial:
        """Polished veined stone."""
        return cls(base_color=color, roughness=0.2, texture=Texture(kind="marble", color_a=color, color_b=vein, scale=scale))

    @classmethod
    def checker(cls, a: Any = "#e5e7eb", b: Any = "#374151", scale: float = 1.0) -> PBRMaterial:
        """Checkerboard; one tile holds 2 x 2 squares."""
        return cls(base_color=a, roughness=0.6, texture=Texture(kind="checker", color_a=a, color_b=b, scale=scale))

    @classmethod
    def skin(cls, color: Any = "#e0ac86") -> PBRMaterial:
        """Living skin: light spreads inside and glows red at thin parts."""
        return cls(base_color=color, roughness=0.45, subsurface=0.85, scatter=0.012, scatter_color="#ff8a70")

    @classmethod
    def wax(cls, color: Any = "#f4e3c1") -> PBRMaterial:
        """Candle wax."""
        return cls(base_color=color, roughness=0.4, subsurface=1.0, scatter=0.03, scatter_color="#ffd9a8")

    @classmethod
    def jade(cls, color: Any = "#4fae7f") -> PBRMaterial:
        """Polished translucent stone."""
        return cls(base_color=color, roughness=0.12, subsurface=1.0, scatter=0.03, scatter_color="#a8ffd0", coat=0.5)

    @classmethod
    def velvet(cls, color: Any = "#7f1d2d") -> PBRMaterial:
        """Cloth with a bright soft rim."""
        return cls(base_color=color, roughness=0.95, sheen=1.0)

    @classmethod
    def car_paint(cls, color: Any = "#b91c1c") -> PBRMaterial:
        """Metallic paint under clear varnish."""
        return cls(base_color=color, metallic=0.55, roughness=0.38, coat=1.0)

    @classmethod
    def surface(cls, kind: str, scale: float | None = None, wet: float = 0.0) -> PBRMaterial:
        """Building and ground surfaces with real relief: brick, tiles, planks, concrete, asphalt, fabric, leather, bark
        or plaster. ``wet`` around 0.4 makes puddles in the low parts of flat ground."""
        presets: dict[str, tuple[str, str, float, float, float]] = {
            "brick": ("#b9aea0", "#8c4632", 1.0, 0.012, 0.9), "tiles": ("#6f747a", "#dfe5e8", 1.2, 0.004, 0.2),
            "planks": ("#4a2f1d", "#a87646", 1.2, 0.006, 0.6), "concrete": ("#85847f", "#aaa8a2", 2.0, 0.006, 0.85),
            "asphalt": ("#26282b", "#4a4c50", 1.5, 0.010, 0.85), "fabric": ("#3b4a66", "#5f7396", 0.05, 0.0008, 0.95),
            "leather": ("#3c2013", "#6b3d23", 0.25, 0.0015, 0.5), "bark": ("#2e2117", "#6f553c", 0.8, 0.03, 0.95),
            "plaster": ("#d8d2c6", "#efeae0", 1.5, 0.004, 0.95)}
        a, b, size, bump, rough = _preset("surface", kind, presets)
        return cls(base_color=b, roughness=rough, bump=bump, wet=wet, sheen=0.4 if kind == "fabric" else 0.0,
                   texture=Texture(kind=kind, color_a=a, color_b=b, scale=scale or size))  # type: ignore[arg-type]

    @classmethod
    def grid(cls, color: Any = "#1f2937", line: Any = "#64748b", scale: float = 1.0) -> PBRMaterial:
        """Thin lines every ``scale`` metres, useful as a measuring floor."""
        return cls(base_color=color, roughness=0.9, texture=Texture(kind="grid", color_a=color, color_b=line, scale=scale))

    @classmethod
    def noise(cls, a: Any = "#6b7f4e", b: Any = "#8b9a62", scale: float = 3.0, seed: int = 0) -> PBRMaterial:
        """Soft mottled colour for ground, stone or plaster."""
        return cls(base_color=a, roughness=0.95,
                   texture=Texture(kind="noise", color_a=a, color_b=b, scale=scale, seed=seed))

    @classmethod
    def hue(cls, index: int, total: int = 8) -> PBRMaterial:
        """Evenly spaced plastic colours, handy for many similar objects."""
        return cls(base_color=colorsys.hsv_to_rgb((index / max(1, total)) % 1, 0.62, 0.92), roughness=0.4)


def _preset(family: str, kind: str, presets: dict[str, Any]) -> Any:
    if kind not in presets:
        raise InvalidParameterError(f"Unknown {family} '{kind}'.", suggestion=f"Use one of {sorted(presets)}.")
    return presets[kind]


def _noise(size: int, cells: tuple[int, int], rng: np.random.Generator) -> NDArray[np.float64]:
    """Tileable value noise with ``cells`` = (vertical, horizontal) lattice cells."""
    lattice = rng.random(cells)
    ys, xs = np.arange(size) / size * cells[0], np.arange(size) / size * cells[1]
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = ys - y0, xs - x0
    fy, fx = (fy * fy * (3 - 2 * fy))[:, None], (fx * fx * (3 - 2 * fx))[None]
    y1, x1 = (y0 + 1) % cells[0], (x0 + 1) % cells[1]
    top = lattice[np.ix_(y0, x0)] * (1 - fx) + lattice[np.ix_(y0, x1)] * fx
    bottom = lattice[np.ix_(y1, x0)] * (1 - fx) + lattice[np.ix_(y1, x1)] * fx
    return top * (1 - fy) + bottom * fy


@lru_cache(maxsize=64)
def _texture_values(kind: str, seed: int, size: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mix between the two colours, and height, both 0..1."""
    rng = np.random.default_rng(seed + 1)
    relief: Any = None
    v, u = np.mgrid[0:size, 0:size] / size
    if kind == "checker":
        t = ((u >= 0.5) ^ (v >= 0.5)).astype(float)
    elif kind == "grid":
        edge = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
        t = (edge < 0.008).astype(float)
    elif kind == "brushed":
        t = 0.6 * _noise(size, (256, 4), rng) + 0.4 * _noise(size, (128, 8), rng)
    elif kind == "wood":
        warp = _noise(size, (4, 2), rng) * 1.6 + _noise(size, (8, 3), rng) * 0.5
        rings = 0.5 + 0.5 * np.sin(2 * np.pi * (v * 7 + warp))
        t = np.clip(0.5 * rings ** 2 + 0.35 * _noise(size, (128, 4), rng) + 0.15 * _noise(size, (256, 8), rng), 0, 1)
    elif kind == "marble":
        warp = np.sum([_noise(size, (2 ** k, 2 ** k), rng) / 2 ** (k - 2) for k in range(2, 7)], axis=0)
        t = (1 - np.abs(np.sin(np.pi * (2 * u + 1.6 * warp)))) ** 6
    elif kind in ("brick", "tiles", "planks"):
        rows, cols, shift, gap = {"brick": (8, 4, 0.5, 0.05), "tiles": (4, 4, 0.0, 0.015), "planks": (6, 1, 0.37, 0.015)}[kind]
        row = np.floor(v * rows).astype(int)
        x = u * cols + shift * (row % 2 if kind == "brick" else row)
        col = np.floor(x).astype(int) % cols
        ax, ay = np.minimum(x % 1, 1 - x % 1) / cols * rows, np.minimum(v * rows % 1, 1 - v * rows % 1)
        wobble = (_noise(size, (32, 32), rng) - 0.5) * (0.05 if kind == "brick" else 0.0)
        face = np.clip((np.minimum(ax, ay) + wobble - gap) / (0.03 if kind == "tiles" else 0.07), 0, 1)
        each = rng.random((rows, cols))[row, col]
        fine = 0.6 * _noise(size, (64, 64), rng) + 0.4 * _noise(size, (128, 128), rng)
        if kind == "planks":
            fine = 0.6 * _noise(size, (192, 6), rng) + 0.4 * _noise(size, (96, 3), rng)
        rough = {"brick": 0.25, "tiles": 0.0, "planks": 0.2}[kind]
        t = face * (0.62 + 0.38 * each) * (1 - 0.35 * fine * (kind != "tiles"))
        relief = face * (1 - rough + rough * fine) * (0.92 + 0.08 * each)
    elif kind == "fabric":
        over = (np.floor(u * 16) + np.floor(v * 16)) % 2
        a, b = np.abs(np.sin(np.pi * u * 16)), np.abs(np.sin(np.pi * v * 16))
        relief = np.where(over > 0, a ** 0.6 * (0.7 + 0.3 * b), b ** 0.6 * (0.7 + 0.3 * a))
        t = relief * (0.8 + 0.2 * _noise(size, (64, 64), rng))
    elif kind == "leather":
        points = rng.random((420, 2))
        from scipy.spatial import cKDTree

        near = cKDTree(points, boxsize=1).query(np.column_stack([v.ravel(), u.ravel()]), k=2)[0]
        relief = np.clip((near[:, 1] - near[:, 0]).reshape(size, size) * 45, 0, 1) ** 0.6
        t = 0.25 + 0.75 * relief * (0.75 + 0.25 * _noise(size, (8, 8), rng))
    elif kind == "bark":
        warp = _noise(size, (4, 8), rng) * 1.4 + _noise(size, (16, 16), rng) * 0.4
        relief = np.abs(np.sin(np.pi * (6 * u + warp))) ** 0.7 * (0.7 + 0.3 * _noise(size, (24, 64), rng))
        t = relief
    elif kind in ("concrete", "asphalt", "plaster"):
        broad = np.sum([_noise(size, (2 ** k, 2 ** k), rng) / 2 ** (k - 1) for k in range(1, 5)], axis=0)
        broad = (broad - broad.min()) / np.ptp(broad)
        grit = 0.5 * _noise(size, (128, 128), rng) + 0.5 * _noise(size, (256, 256), rng)
        part = {"concrete": 0.25, "asphalt": 0.4, "plaster": 0.3}[kind]
        relief = broad * (1 - part) + grit * part
        t = 0.6 * grit + 0.4 * broad
    else:
        t = np.sum([_noise(size, (2 ** k, 2 ** k), rng) / 2 ** (k - 1) for k in range(2, 8)], axis=0)
        t = (t - t.min()) / (t.max() - t.min())
    t = np.asarray(t, dtype=np.float64)
    relief = t if relief is None else np.asarray(relief, dtype=np.float64)
    t.setflags(write=False)
    relief.setflags(write=False)
    return t, relief


@lru_cache(maxsize=64)
def _texture_image(tex: Texture, size: int) -> NDArray[np.uint8]:
    t = _texture_values(tex.kind, tex.seed, size)[0]
    a, b = np.array(tex.color_a), np.array(tex.color_b)
    out = np.asarray(np.round((a + (b - a) * np.asarray(t)[..., None]) * 255), dtype=np.uint8)
    out.setflags(write=False)
    return out
