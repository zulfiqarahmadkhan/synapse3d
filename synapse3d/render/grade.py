"""Film finish: exposure, glow around bright spots, film-like contrast, colour mood, vignette and grain."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy.ndimage import gaussian_filter1d, zoom

from ..core.errors import InvalidParameterError

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


class Look(BaseModel):
    """How the finished picture is developed. Start from a preset: ``Look.preset("film", bloom=0.1)``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exposure: float = Field(0.3, ge=-10, le=10)  # stops: +1 is twice as bright
    contrast: float = Field(1.25, ge=0.5, le=3)
    saturation: float = Field(1.05, ge=0, le=3)
    warmth: float = Field(0.0, ge=-1, le=1)  # below 0 is colder
    split: float = Field(0.25, ge=0, le=1)  # cool shadows against warm highlights
    bloom: float = Field(0.06, ge=0, le=1)
    vignette: float = Field(0.18, ge=0, le=1)
    grain: float = Field(0.006, ge=0, le=0.2)
    bars: float | None = Field(None, ge=1, le=4)  # black bars to this width:height, e.g. 2.39

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as exc:
            problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            raise InvalidParameterError("Invalid look: " + "; ".join(problems),
                                        suggestion=f"Valid fields: {list(type(self).model_fields)}.") from exc

    @classmethod
    def preset(cls, name: str, **changes: Any) -> Look:
        """A named look, with any fields changed."""
        if name not in LOOKS:
            raise InvalidParameterError(f"Unknown look '{name}'.", suggestion=f"Use one of {sorted(LOOKS)} or a Look(...).")
        return cls(**{**LOOKS[name], **changes})

    def develop(self, light: np.ndarray, frame: int = 0) -> np.ndarray:
        """Linear light to finished sRGB bytes. ``frame`` makes the grain move."""
        h, w = light.shape[:2]
        x = np.maximum(light, 0).astype(np.float32) * np.float32(2 ** self.exposure)
        if self.bloom:
            x = x * (1 - self.bloom) + _bloom(x) * self.bloom
        v, u = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
        if self.vignette:
            x *= (1 / (1 + self.vignette * 0.55 * (u * u + v * v)) ** 2)[..., None]
        if self.warmth:
            x *= np.array([1 + 0.22 * self.warmth, 1.0, 1 - 0.26 * self.warmth], dtype=np.float32)
        mix = 0.12  # very bright colours turn toward white, as on film
        x = x * (1 - mix) + x.mean(axis=-1, keepdims=True) * mix
        c = self.contrast
        x = np.power(x, c)
        x /= x + 0.18 ** c * (1 / 0.18 - 1)
        y = (x @ LUMA)[..., None]
        x = y + (x - y) * (self.saturation / (1 - mix * 0.8))
        if self.split:
            tone = np.clip(y / 0.45, 0, 1)
            cool, warm = np.array([-0.010, 0.001, 0.014], dtype=np.float32), np.array([0.045, 0.008, -0.050], dtype=np.float32)
            x = x + self.split * (cool * (1 - tone) * y / (y + 0.02) + warm * tone * (1 - y) * 1.6)
        x = np.clip(x, 0, 1)
        s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055)
        if self.grain:
            noise = np.random.default_rng(1000 + frame).standard_normal((h, w), dtype=np.float32)
            noise = gaussian_filter1d(gaussian_filter1d(noise, 0.6, axis=0), 0.6, axis=1) * 2
            s = s + (noise * self.grain * np.sqrt(np.clip(1.15 - y[..., 0], 0, 1)))[..., None]
        if self.bars is not None:
            keep = min(h, round(w / self.bars))
            cut = (h - keep) // 2
            if cut > 0:
                s[:cut] = s[h - cut:] = 0
        return np.ascontiguousarray(np.round(np.clip(s, 0, 1) * 255).astype(np.uint8))


LOOKS: dict[str, dict[str, Any]] = {
    "film": {}, "clean": {"split": 0.0, "grain": 0.0, "vignette": 0.0, "bloom": 0.03, "contrast": 1.15, "saturation": 1.0},
    "warm": {"warmth": 0.35, "split": 0.35, "bloom": 0.09}, "cold": {"warmth": -0.4, "saturation": 0.85, "contrast": 1.35},
    "dream": {"bloom": 0.25, "contrast": 1.05, "warmth": 0.15}, "noir": {"saturation": 0.0, "contrast": 1.6, "grain": 0.018, "vignette": 0.5, "split": 0.0},
    "blockbuster": {"split": 0.9, "contrast": 1.4, "bloom": 0.08, "vignette": 0.35, "bars": 2.39}}


def pick(look: Any) -> Look | None:
    """Turn a preset name or a :class:`Look` into a Look."""
    if look is None or isinstance(look, Look):
        return look
    if isinstance(look, str):
        return Look.preset(look)
    raise InvalidParameterError(f"A look must be a name or a Look, got {look!r}.", suggestion=f"Use one of {sorted(LOOKS)}.")


def _bloom(x: np.ndarray) -> np.ndarray:
    """Sum of ever wider blurs, each made on a smaller copy of the picture."""
    h, w = x.shape[:2]
    out, small, total = np.zeros_like(x), x, 0.0
    for level in range(6):
        if min(small.shape[:2]) < 8:
            break
        a = np.pad(small, ((0, small.shape[0] % 2), (0, small.shape[1] % 2), (0, 0)), mode="edge")
        small = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4
        blurred = gaussian_filter1d(gaussian_filter1d(small, 1.6, axis=0, mode="nearest"), 1.6, axis=1, mode="nearest")
        weight = 0.8 ** level
        out += weight * zoom(blurred, (h / small.shape[0], w / small.shape[1], 1), order=1, mode="nearest", grid_mode=True)[:h, :w]
        total += weight
    return np.asarray(out / max(total, 1e-6)) if total else x
