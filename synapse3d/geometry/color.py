"""Colour maps that turn numbers into colours."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.errors import InvalidParameterError
from ..core.math3d import Array
from ..materials.pbr import parse_color

COLORMAPS: dict[str, tuple[str, ...]] = {
    "viridis": ("#440154", "#46327e", "#365c8d", "#277f8e", "#1fa187", "#4ac16d", "#a0da39", "#fde725"),
    "heat": ("#0b0724", "#4a0c6b", "#a52c60", "#e55c30", "#fbb61a", "#fcffa4"),
    "coolwarm": ("#3b4cc0", "#7b9ff9", "#c0d4f5", "#f2cbb7", "#ee8468", "#b40426"),
    "terrain": ("#2c5aa0", "#5fa8d3", "#e8d8a0", "#6aa84f", "#8d6e4a", "#f5f5f5"),
    "gray": ("#111111", "#f5f5f5"),
}


def colorize(values: Any, colormap: str | tuple[Any, ...] | list[Any] = "viridis", limits: tuple[float, float] | None = None) -> Array:
    """sRGB colours for ``values``. ``colormap`` is a name or a list of colours; ``limits`` fixes the scale."""
    v = np.asarray(values, dtype=np.float64)
    if isinstance(colormap, str):
        if colormap not in COLORMAPS:
            raise InvalidParameterError(f"Unknown colormap '{colormap}'.",
                                        suggestion=f"Use one of {sorted(COLORMAPS)} or a list of colours.")
        colormap = COLORMAPS[colormap]
    stops = np.array([parse_color(c) for c in colormap])
    lo, hi = limits or (float(np.nanmin(v)), float(np.nanmax(v)))
    u = np.clip((np.nan_to_num(v, nan=lo) - lo) / ((hi - lo) or 1.0), 0, 1)
    at = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(u, at, stops[:, k]) for k in range(3)], axis=-1)
