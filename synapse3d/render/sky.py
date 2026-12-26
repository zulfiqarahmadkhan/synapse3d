"""Daylight computed from how air and haze scatter sunlight, with optional clouds."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.ndimage import zoom

from ..core.math3d import Array
from ..geometry.tools import noise

EARTH, TOP = 6.36e6, 6.42e6
RAYLEIGH, OZONE = np.array([5.8e-6, 13.5e-6, 33.1e-6]), np.array([0.65e-6, 1.88e-6, 0.085e-6])
LUMA = np.array([0.2126, 0.7152, 0.0722])


class Daylight(NamedTuple):
    """Sky picture (linear light, 2:1 panorama), and the colour and strength of direct sunlight."""

    sky: Array
    sun: Array
    toward: Array


def directions(h: int, w: int) -> Array:
    """Unit direction of every pixel of a 2:1 panorama."""
    v, u = np.meshgrid((np.arange(h) + 0.5) / h * np.pi, ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi, indexing="ij")
    return np.stack([np.sin(v) * np.sin(u), np.cos(v), -np.sin(v) * np.cos(u)], axis=-1)


def _leave(p: Array, d: Array, radius: float) -> Array:
    b = (p * d).sum(axis=-1)
    return -b + np.sqrt(np.maximum(b * b - (p * p).sum(axis=-1) + radius * radius, 0))


def _air(p: Array) -> tuple[Array, Array, Array]:
    h = np.maximum(np.linalg.norm(p, axis=-1) - EARTH, 0)
    return np.exp(-h / 8000), np.exp(-h / 1200), np.maximum(0, 1 - np.abs(h - 25000) / 15000)


def _shine(p: Array, sun: Array, haze: float, steps: int = 10) -> Array:
    """Share of sunlight that reaches each point through the air."""
    length = _leave(p, sun, TOP)
    total = np.zeros((*p.shape[:-1], 3))
    for i in range(steps):
        a, m, o = _air(p + sun * (length * (i + 0.5) / steps)[..., None])
        total += ((a[..., None] * RAYLEIGH) + (m * 2.2e-5 * haze)[..., None] + o[..., None] * OZONE) * (length / steps)[..., None]
    b = (p * sun).sum(axis=-1)  # the ground hides the sun
    dark = (b < 0) & ((p * p).sum(axis=-1) - b * b < (EARTH - 200) ** 2)
    return np.exp(-total) * ~dark[..., None]


@lru_cache(maxsize=6)
def daylight(elevation: float, azimuth: float, haze: float = 1.0, clouds: float = 0.0, seed: int = 0) -> Daylight:
    """Light for a sun ``elevation`` degrees above the horizon. ``azimuth`` 0 is +Z and 90 is +X.

    The overall level is evened out, as a camera would do, so a sunset is only a little darker than noon.
    """
    e, a = np.radians(elevation), np.radians(azimuth)
    sun = np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    d = directions(128, 256)
    up = np.where(d[..., 1:2] < 0.004, np.concatenate([d[..., :1], np.full_like(d[..., :1], 0.004), d[..., 2:]], axis=-1), d)
    up /= np.linalg.norm(up, axis=-1, keepdims=True)
    eye = np.array([0, EARTH + 50.0, 0])
    length = _leave(np.broadcast_to(eye, up.shape), up, TOP)
    c = up @ sun
    g = 0.78
    ray, mie = 3 / (16 * np.pi) * (1 + c * c), (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * c) ** 1.5)
    depth, sky = np.zeros((*c.shape, 3)), np.zeros((*c.shape, 3))
    edges = np.linspace(0, 1, 33) ** 2  # shorter steps near the eye, where the air is dense
    for near, far in zip(edges[:-1], edges[1:], strict=True):
        p, step = eye + up * (length * (near + far) / 2)[..., None], (length * (far - near))[..., None]
        r, m, o = (x[..., None] for x in _air(p))
        cut = r * RAYLEIGH + m * 2.2e-5 * haze + o * OZONE
        light = _shine(p, sun, haze)
        scattered = r * RAYLEIGH * (ray[..., None] + 0.1) + m * 2e-5 * haze * (mie[..., None] + 0.02)  # the constants stand for repeated scattering
        sky += np.exp(-depth - cut * step / 2) * scattered * light * step
        depth += cut * step
    beam = _shine(eye[None], sun, haze)[0]
    weight = np.sin((np.arange(128) + 0.5) / 128 * np.pi) * np.pi / 128 * 2 * np.pi / 256
    dome = ((sky * np.maximum(d[..., 1:2], 0)).sum(axis=1) * weight[:, None]).sum(axis=0)
    level = 3.4 / max(float((beam * 0.8 + dome) @ LUMA), 1e-5) ** 0.88
    sky, beam, dome = sky * level, beam * level, dome * level
    size = 8 if clouds > 0 else 4
    sky = np.stack([np.maximum(zoom(np.pad(sky[..., k], ((0, 0), (2, 2)), mode="wrap"), size, order=1)[:, 2 * size:-2 * size], 0) for k in range(3)], axis=-1)
    d = directions(*sky.shape[:2])
    if clouds > 0:
        sky = _add_clouds(sky, d, sun, beam, dome, clouds, seed)
    ground = 0.22 * (beam * max(sun[1], 0) + dome) / np.pi * np.array([1.0, 0.95, 0.85])
    share = np.clip(-d[..., 1:2] * 60, 0, 1)
    return Daylight(sky * (1 - share) + ground * share, beam, sun)


def _add_clouds(sky: Array, d: Array, sun: Array, beam: Array, dome: Array, cover: float, seed: int) -> Array:
    out, flat = sky.reshape(-1, 3).copy(), d.reshape(-1, 3)
    high = np.flatnonzero(flat[:, 1] > 0.02)
    v = flat[high]
    p = v[:, [0, 2]] / (v[:, 1:2] + 0.08)

    def thickness(q: Array) -> Array:
        n = noise(np.column_stack([q[:, 0] * 0.9, np.full(len(q), 3.1), q[:, 1] * 1.3]), seed, 6) * 0.5 + 0.5
        return np.clip((n - (0.86 - 0.62 * cover)) / 0.3, 0, 1)
    t = thickness(p)
    side = sun[[0, 2]] / max(float(np.hypot(sun[0], sun[2])), 1e-3)
    lit = np.exp(-1.6 * thickness(p + side * 0.16)) * (0.35 + 0.65 * np.exp(-1.2 * t))
    c = np.maximum(v @ sun, 0)
    glow = 0.30 + 0.9 * c ** 8 * np.exp(-2.5 * t) + 2.5 * c ** 60 * np.exp(-4 * t)
    color = beam * (lit * glow)[:, None] + dome * 0.30 * (0.55 + 0.45 * (1 - t))[:, None]
    alpha = (1 - np.exp(-3.2 * t)) * np.clip((v[:, 1] - 0.02) / 0.10, 0, 1)
    out[high] = out[high] * (1 - alpha[:, None]) + color * alpha[:, None]
    return out.reshape(sky.shape)


def parse(name: str) -> tuple[float, float, float, float, int] | None:
    """Settings hidden in an environment name such as ``sun:35:40:1:0:0``."""
    if not name.startswith("sun:"):
        return None
    e, a, haze, clouds, seed = name.split(":")[1:]
    return float(e), float(a), float(haze), float(clouds), int(seed)
