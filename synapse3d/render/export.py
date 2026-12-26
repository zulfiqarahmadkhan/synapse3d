"""Static mesh export for CAD, printing and other tools."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..core import math3d as m3
from ..core.errors import ExportError
from .video import output_path

if TYPE_CHECKING:
    from ..core.scene import Scene


def export_mesh(scene: Scene, path: str | Path, time: float | None = None) -> Path:
    """Write every visible mesh at ``time`` as one merged ``.stl``, ``.obj`` or ``.ply`` in metres, Y up."""
    import trimesh

    out = output_path(path, (".stl", ".obj", ".ply"))
    before = scene.time
    try:
        if time is not None:
            scene.evaluate(time)
        meshes = [m for m in scene.nodes if any(m is x for x in m.meshes()) and m.visible]
        if not meshes:
            raise ExportError("The scene has no meshes to export.", suggestion="Add an object first.")
        verts, faces, normals, start = [], [], [], 0
        for m in meshes:
            matrix, g = m.world_matrix, m.geometry  # type: ignore[attr-defined]
            verts.append(m3.transform_points(matrix, g.positions))
            n = g.normals @ np.linalg.inv(matrix[:3, :3])
            normals.append(n / np.linalg.norm(n, axis=1)[:, None])
            faces.append(g.faces + start)
            start += len(g.positions)
    finally:
        scene.evaluate(before)
    trimesh.Trimesh(np.vstack(verts), np.vstack(faces), vertex_normals=np.vstack(normals), process=False).export(str(out))
    return out
