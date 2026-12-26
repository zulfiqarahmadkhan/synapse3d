"""Vectors, quaternions ``(x, y, z, w)``, 4x4 matrices and splines.

Conventions: right-handed, Y up, metres, degrees at the public API. ``+X`` is right, ``+Z`` is the front
of an object (the glTF asset convention). Cameras and lights look along their local ``-Z``.
Euler angles are intrinsic X, then Y, then Z.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .errors import InvalidParameterError

Array = NDArray[np.float64]
VecLike = Sequence[float] | NDArray[Any]

IDENTITY_QUAT: Array = np.array([0.0, 0.0, 0.0, 1.0])
UP: Array = np.array([0.0, 1.0, 0.0])


def vec(value: Any, n: int = 3, name: str = "vector") -> Array:
    """Validate ``value`` as ``n`` finite numbers and return a fresh float array."""
    try:
        out = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidParameterError(f"'{name}' must be {n} numbers, got {value!r}.",
                                    suggestion=f"Pass a tuple of {n} numbers.") from exc
    if out.shape != (n,) or not np.all(np.isfinite(out)):
        raise InvalidParameterError(f"'{name}' must be {n} finite numbers, got {value!r}.",
                                    suggestion=f"Pass a tuple of {n} finite numbers.")
    return out


def number(value: Any, name: str, *, minimum: float | None = None, above: float | None = None,
           maximum: float | None = None) -> float:
    """Validate a finite scalar. ``minimum``/``maximum`` are inclusive, ``above`` is exclusive."""
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidParameterError(f"'{name}' must be a number, got {value!r}.",
                                    suggestion=f"Pass a number for {name}.") from exc
    if not math.isfinite(out):
        raise InvalidParameterError(f"'{name}' must be finite, got {out}.", suggestion=f"Pass a finite {name}.")
    if above is not None and out <= above:
        raise InvalidParameterError(f"'{name}' must be greater than {above:g}, got {out:g}.",
                                    suggestion=f"Use a {name} above {above:g} (units are metres and seconds).")
    if minimum is not None and out < minimum:
        raise InvalidParameterError(f"'{name}' must be at least {minimum:g}, got {out:g}.",
                                    suggestion=f"Raise {name} to {minimum:g} or more.")
    if maximum is not None and out > maximum:
        raise InvalidParameterError(f"'{name}' must be at most {maximum:g}, got {out:g}.",
                                    suggestion=f"Lower {name} to {maximum:g} or less.")
    return out


def normalize(v: VecLike, fallback: VecLike | None = None) -> Array:
    """Return ``v`` with unit length, or ``fallback`` when it is (nearly) zero."""
    a = np.asarray(v, dtype=np.float64)
    length = float(np.linalg.norm(a))
    if length < 1e-12:
        if fallback is None:
            raise InvalidParameterError("Cannot normalize a zero-length vector.",
                                        suggestion="Use two distinct points or a non-zero direction.")
        return np.array(fallback, dtype=np.float64)
    return a / length


# --- quaternions -----------------------------------------------------------------------------------------

def quat_mul(a: Array, b: Array) -> Array:
    """Hamilton product: rotate by ``b`` first, then by ``a``."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def quat_inv(q: Array) -> Array:
    """Inverse of a unit quaternion."""
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_axis_angle(axis: VecLike, degrees: float) -> Array:
    """Rotation of ``degrees`` about ``axis``."""
    a = normalize(axis)
    half = math.radians(degrees) / 2
    return np.array([*(a * math.sin(half)), math.cos(half)])


def quat_from_euler(degrees: VecLike) -> Array:
    """Intrinsic X-Y-Z Euler angles in degrees to a quaternion."""
    x, y, z = degrees
    return quat_mul(quat_mul(quat_axis_angle((1, 0, 0), x), quat_axis_angle((0, 1, 0), y)),
                    quat_axis_angle((0, 0, 1), z))


def quat_to_matrix(q: Array) -> Array:
    """Unit quaternion to a 3x3 rotation matrix."""
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_from_matrix(m: Array) -> Array:
    """3x3 rotation matrix to a unit quaternion."""
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s])
    else:
        i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1e-18, 1.0 + m[i, i] - m[j, j] - m[k, k])) * 2
        q = np.zeros(4)
        q[i], q[j], q[k] = 0.25 * s, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
        q[3] = (m[k, j] - m[j, k]) / s
    return q / np.linalg.norm(q)


def quat_to_euler(q: Array) -> Array:
    """Unit quaternion to intrinsic X-Y-Z Euler angles in degrees."""
    m = quat_to_matrix(q)
    sy = min(1.0, max(-1.0, float(m[0, 2])))
    y = math.asin(sy)
    if abs(sy) < 1 - 1e-9:
        x, z = math.atan2(-m[1, 2], m[2, 2]), math.atan2(-m[0, 1], m[0, 0])
    else:
        x, z = math.atan2(m[2, 1], m[1, 1]), 0.0
    return np.degrees(np.array([x, y, z])) + 0.0


def quat_rotate(q: Array, v: VecLike) -> Array:
    """Rotate vector ``v`` by ``q``."""
    return quat_to_matrix(q) @ np.asarray(v, dtype=np.float64)


def quat_slerp(a: Array, b: Array, u: float) -> Array:
    """Shortest-arc interpolation. ``u`` outside 0..1 extrapolates, which overshooting easings need."""
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9999995:
        out = a + (b - a) * u
    else:
        th = math.acos(min(1.0, d))
        out = (math.sin((1 - u) * th) * a + math.sin(u * th) * b) / math.sin(th)
    return out / np.linalg.norm(out)


def quat_between(a: VecLike, b: VecLike) -> Array:
    """Shortest rotation that turns direction ``a`` into direction ``b``."""
    u, v = normalize(a), normalize(b)
    d = float(np.dot(u, v))
    if d < -1 + 1e-10:
        side = np.cross(u, (1, 0, 0)) if abs(u[0]) < 0.9 else np.cross(u, (0, 1, 0))
        return quat_axis_angle(side, 180)
    q = np.array([*np.cross(u, v), 1 + d])
    return q / np.linalg.norm(q)


def quat_look(direction: VecLike, *, forward_sign: float = 1.0, up: VecLike = UP) -> Array:
    """Orientation whose local ``forward_sign * Z`` axis points along ``direction``, kept upright."""
    z = normalize(direction) * forward_sign
    x = np.cross(np.asarray(up, dtype=np.float64), z)
    if np.linalg.norm(x) < 1e-8:  # looking straight up or down
        x = np.array([1.0, 0.0, 0.0])
    x = normalize(x)
    return quat_from_matrix(np.column_stack([x, np.cross(z, x), z]))


# --- matrices --------------------------------------------------------------------------------------------

def compose(position: Array, quaternion: Array, scale: Array) -> Array:
    """Build a 4x4 matrix: scale, then rotate, then translate."""
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(quaternion) * scale
    m[:3, 3] = position
    return m


def decompose(m: NDArray[Any]) -> tuple[Array, Array, Array]:
    """Split a 4x4 matrix into position, quaternion and scale. Shear is dropped."""
    s = np.linalg.norm(m[:3, :3], axis=0)
    if np.linalg.det(m[:3, :3]) < 0:
        s[0] = -s[0]
    x = m[:3, 0] / s[0]
    y = m[:3, 1] / s[1]
    y = normalize(y - x * np.dot(x, y))
    return m[:3, 3].copy(), quat_from_matrix(np.column_stack([x, y, np.cross(x, y)])), s


def transform_points(m: NDArray[Any], points: Array) -> Array:
    """Apply a 4x4 matrix to an ``(n, 3)`` array."""
    return points @ m[:3, :3].T + m[:3, 3]


# --- splines ---------------------------------------------------------------------------------------------

class CatmullRom:
    """Centripetal Catmull-Rom curve through every given point, sampled at constant speed."""

    def __init__(self, points: Sequence[VecLike], closed: bool = False, samples: int = 64) -> None:
        pts = [vec(p, 3, "spline point") for p in points]
        keep = [p for i, p in enumerate(pts) if i == 0 or np.linalg.norm(p - pts[i - 1]) > 1e-9]
        if closed and len(keep) > 2 and np.linalg.norm(keep[0] - keep[-1]) < 1e-9:
            keep.pop()
        if len(keep) < (3 if closed else 2):
            raise InvalidParameterError(
                "Degenerate spline: too few distinct points.", distinct_points=len(keep),
                suggestion="Give at least 2 distinct points (3 for a closed path).")
        p = np.array(keep)
        if closed:
            ctrl = np.vstack([p[-1], p, p[0], p[1]])
        else:
            ctrl = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
        self.closed = closed
        out = []
        for i in range(len(ctrl) - 3):
            p0, p1, p2, p3 = ctrl[i:i + 4]
            t1 = float(np.linalg.norm(p1 - p0)) ** 0.5
            t2 = t1 + float(np.linalg.norm(p2 - p1)) ** 0.5
            t3 = t2 + float(np.linalg.norm(p3 - p2)) ** 0.5
            t = np.linspace(t1, t2, samples, endpoint=False)[:, None]
            a1 = (t1 - t) / t1 * p0 + t / t1 * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / t2 * a1 + t / t2 * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
        out.append((p[0] if closed else p[-1])[None])
        self._pts = np.vstack(out)
        self._len = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self._pts, axis=0), axis=1))])

    @property
    def length(self) -> float:
        """Total arc length."""
        return float(self._len[-1])

    def point(self, u: float) -> Array:
        """Point at the arc-length fraction ``u`` (clamped to 0..1)."""
        s = min(1.0, max(0.0, u)) * self.length
        return np.array([np.interp(s, self._len, self._pts[:, k]) for k in range(3)])

    def tangent(self, u: float) -> Array:
        """Unit direction of travel at ``u``."""
        h = 1e-3
        a, b = max(0.0, u - h), min(1.0, u + h)
        return normalize(self.point(b) - self.point(a), fallback=(0, 0, 1))
