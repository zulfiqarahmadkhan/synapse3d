"""Easing curves: map progress 0..1 to eased progress, with 0 -> 0 and 1 -> 1 exactly."""

from __future__ import annotations

import math
from collections.abc import Callable

from ..core import math3d as m3
from ..core.errors import InvalidParameterError

EaseFn = Callable[[float], float]


def _in_out(f: EaseFn) -> EaseFn:
    return lambda u: f(2 * u) / 2 if u < 0.5 else 1 - f(2 - 2 * u) / 2


def _out(f: EaseFn) -> EaseFn:
    return lambda u: 1 - f(1 - u)


def _bounce(u: float) -> float:
    if u < 1 / 2.75:
        return 7.5625 * u * u
    for shift, base in ((1.5, 0.75), (2.25, 0.9375), (2.625, 0.984375)):
        if u < (shift + (0.5 if shift == 1.5 else 0.25 if shift == 2.25 else 0.125)) / 2.75:
            return 7.5625 * (u - shift / 2.75) ** 2 + base
    return 1.0


def _elastic(u: float) -> float:
    return 1.0 if u >= 1 else 2 ** (-10 * u) * math.sin((u * 10 - 0.75) * 2 * math.pi / 3) + 1


def spring_curve(stiffness: float, damping: float, mass: float = 1.0) -> tuple[EaseFn, float]:
    """Step response of a damped spring: a function of time in seconds, and the time to settle within 0.1%."""
    k = m3.number(stiffness, "stiffness", above=0)
    c = m3.number(damping, "damping", above=0)
    m = m3.number(mass, "mass", above=0)
    w0, z = math.sqrt(k / m), c / (2 * math.sqrt(k * m))
    if abs(z - 1) < 1e-6:
        def x(t: float) -> float:
            return 1 - math.exp(-w0 * t) * (1 + w0 * t)
        rate = w0 * 0.75
    elif z < 1:
        wd = w0 * math.sqrt(1 - z * z)

        def x(t: float) -> float:
            return 1 - math.exp(-z * w0 * t) * (math.cos(wd * t) + z * w0 / wd * math.sin(wd * t))
        rate = z * w0
    else:
        s = w0 * math.sqrt(z * z - 1)
        r1, r2 = -z * w0 + s, -z * w0 - s

        def x(t: float) -> float:
            return 1 - (r2 * math.exp(r1 * t) - r1 * math.exp(r2 * t)) / (r2 - r1)
        rate = -r1
    return x, math.log(1000) / rate


def _spring_ease() -> EaseFn:
    x, settle = spring_curve(120, 12)
    rest = 1 - x(settle)
    return lambda u: x(u * settle) + rest * u


class Ease:
    """Named easing curves. Any ``f(u) -> float`` with ``f(0) = 0`` and ``f(1) = 1`` can be used instead."""

    LINEAR: EaseFn = staticmethod(lambda u: u)
    SMOOTH: EaseFn = staticmethod(lambda u: u * u * (3 - 2 * u))
    QUAD_IN: EaseFn = staticmethod(lambda u: u * u)
    QUAD_OUT: EaseFn = staticmethod(_out(lambda u: u * u))
    QUAD_IN_OUT: EaseFn = staticmethod(_in_out(lambda u: u * u))
    CUBIC_IN: EaseFn = staticmethod(lambda u: u ** 3)
    CUBIC_OUT: EaseFn = staticmethod(_out(lambda u: u ** 3))
    CUBIC_IN_OUT: EaseFn = staticmethod(_in_out(lambda u: u ** 3))
    BACK_IN: EaseFn = staticmethod(lambda u: u * u * (2.70158 * u - 1.70158))
    BACK_OUT: EaseFn = staticmethod(_out(lambda u: u * u * (2.70158 * u - 1.70158)))
    ELASTIC: EaseFn = staticmethod(_elastic)
    BOUNCE: EaseFn = staticmethod(_bounce)
    SPRING: EaseFn = staticmethod(_spring_ease())


def resolve_ease(ease: EaseFn | str) -> EaseFn:
    """Accept a curve or its name and pin the end points to exactly 0 and 1."""
    if isinstance(ease, str):
        fn = getattr(Ease, ease.upper(), None)
        if fn is None:
            raise InvalidParameterError(f"Unknown ease '{ease}'.",
                                        suggestion=f"Use one of {[n for n in vars(Ease) if n.isupper()]}.")
    else:
        fn = ease
    if not callable(fn):
        raise InvalidParameterError("ease must be an Ease curve, a name or a function.", suggestion="e.g. Ease.SMOOTH.")
    return lambda u: 0.0 if u <= 0 else 1.0 if u >= 1 else float(fn(u))
