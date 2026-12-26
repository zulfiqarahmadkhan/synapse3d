"""Moving water surface."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import math3d as m3
from ..core.math3d import Array
from ..geometry.fields import grid_faces
from ..geometry.mesh import Geometry, Mesh
from ..materials.pbr import PBRMaterial


class Water(Mesh):
    """Sheet of sea or lake with rolling Gerstner waves around y = 0.

    ``waves`` is the height from the middle to a crest in metres and ``length`` the distance between crests.
    :meth:`height_at` tells how high the water stands, so that a boat can float on it.
    """

    kind = "water"

    def __init__(self, size: float | tuple[float, float] = 20.0, waves: float = 0.12, length: float = 2.5, direction: float = 30.0,
                 color: Any = "#1c6f8c", resolution: int = 120, name: str | None = None, seed: int = 0) -> None:
        w, d = m3.vec([size] * 2 if np.isscalar(size) else size, 2, "size")
        n = int(m3.number(resolution, "resolution", minimum=4, maximum=600)) + 1
        x, z = np.meshgrid(np.linspace(-w / 2, w / 2, n), np.linspace(-d / 2, d / 2, n), indexing="ij")
        flat = np.column_stack([x.ravel(), np.zeros(n * n), z.ravel()])
        rng = np.random.default_rng(seed)
        high, long = m3.number(waves, "waves", minimum=0), m3.number(length, "length", above=0)
        share = np.array([.42, .24, .15, .11, .08])
        self._long = long * np.array([1, .63, .41, .27, .17])
        self._tall = high * share
        angle = np.radians(direction + np.array([0, 24, -31, 47, -58]) + rng.uniform(-8, 8, 5))
        self._way = np.column_stack([np.cos(angle), np.sin(angle)])
        self._shift = rng.uniform(0, 2 * np.pi, 5)
        super().__init__(Geometry.from_arrays(flat, grid_faces(n, n), crease=89), PBRMaterial(base_color=color, roughness=.08), name)
        self._rest = self.geometry
        self.set_ghost()
        self.cast_shadow = False
        self.add_updater(lambda _, t: setattr(self, "geometry", self._rest.deformed(self._move(self._rest.positions, t))))

    def _move(self, p: Array, t: float) -> Array:
        k = 2 * np.pi / self._long
        phase = p[:, [0, 2]] @ self._way.T * k - np.sqrt(9.81 * k) * t + self._shift
        side = .75 * self._tall * np.cos(phase)
        out = p.copy()
        out[:, 0] += side @ self._way[:, 0]
        out[:, 2] += side @ self._way[:, 1]
        out[:, 1] += (self._tall * np.sin(phase)).sum(axis=1)
        return out

    def height_at(self, x: float, z: float, t: float) -> float:
        """Water level at a local position and time."""
        p = np.array([[x, 0.0, z]])
        for _ in range(4):  # undo the sideways motion of the waves
            q = self._move(p, t)
            p[0, 0] += x - q[0, 0]
            p[0, 2] += z - q[0, 2]
        return float(self._move(p, t)[0, 1])
