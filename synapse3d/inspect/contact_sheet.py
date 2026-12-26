"""The 2x2 diagnostic picture: camera, top plan, side elevation and labelled wireframe."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core import math3d as m3
from ..core.math3d import Array
from ..core.node import Bounds, SceneNode
from ..geometry.primitives import default_font
from ..render.engine import View
from ..render.video import output_path
from .diagnostics import SpatialReport

if TYPE_CHECKING:
    from ..core.scene import Scene

_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
_AXES = [((1, 0, 0), "#ff6b6b", "X"), ((0, 1, 0), "#69db7c", "Y"), ((0, 0, 1), "#74a7ff", "Z")]


def _focus(scene: Scene) -> Bounds:
    """Bounds of the objects of interest, ignoring large flat floors."""
    objects = [o for o in scene.objects if o.visible]
    boxes = [o.bounds for o in objects if not o.fixed] or [o.bounds for o in objects]
    if not boxes:
        return Bounds(-np.ones(3), np.ones(3))
    return Bounds(np.array([b.min for b in boxes]).min(axis=0), np.array([b.max for b in boxes]).max(axis=0))


def _view(box: Bounds, direction: Any, up: Any, aspect: float) -> View:
    """Orthographic view from ``direction`` that fits ``box``."""
    q = m3.quat_look(-np.asarray(direction, dtype=float), forward_sign=-1, up=up)
    axes = m3.quat_to_matrix(q)
    local = (box.corners - box.center) @ axes
    span = np.maximum(local.max(axis=0) - local.min(axis=0), 0.05)
    height = max(span[1], span[0] / aspect) * 1.35
    return View(m3.compose(box.center + m3.normalize(direction) * (float(np.linalg.norm(box.size)) + 50), q, np.ones(3)), ortho=height)


def render_diagnostic(scene: Scene, path: str | Path | None, time: float | None) -> np.ndarray:
    """Draw the sheet. Colliding objects get red boxes, floating ones orange."""
    out = output_path(path, (".png", ".jpg", ".jpeg", ".webp")) if path is not None else None
    before = scene.time
    try:
        if time is not None:
            scene.evaluate(time)
        report = scene.inspect()
        w = 800
        h = max(300, min(1200, round(w * scene.resolution[1] / scene.resolution[0])))
        box = _focus(scene)
        r = scene.renderer
        front = np.array([0.0, 0, 1])
        views = [("Camera", r.camera_view(), False), ("Top (X right, Z down)", _view(box, (0, 1, 0), -front, w / h), False),
                 ("Side from +X (Z left, Y up)", _view(box, (1, 0, 0), (0, 1, 0), w / h), False),
                 ("Isometric", _view(box, (1, 0.8, 1), (0, 1, 0), w / h), True)]
        sheet = Image.new("RGB", (2 * w + 6, 2 * h + 6), "#0b1220")
        for i, (title, view, wire) in enumerate(views):
            tile = Image.fromarray(r.draw(view, w, h, wire))
            _annotate(tile, scene, view, title, report, boxes=wire, labels=i > 0)
            sheet.paste(tile, ((i % 2) * (w + 6), (i // 2) * (h + 6)))
    finally:
        scene.evaluate(before)
    if out is not None:
        sheet.save(out)
    return np.asarray(sheet)


def _annotate(tile: Image.Image, scene: Scene, view: View, title: str, report: SpatialReport, boxes: bool, labels: bool) -> None:
    draw = ImageDraw.Draw(tile, "RGBA")
    w, h = tile.size
    font = ImageFont.truetype(str(default_font()), 15)
    small = ImageFont.truetype(str(default_font()), 13)
    collided = {n for c in report.collisions for n in c.pair}
    floating = {n for i in report.issues if i.code in ("FLOATING", "NO_FLOOR") for n in i.nodes}

    def color(node: SceneNode) -> str:
        return "#ff5555" if node.name in collided else "#ffb454" if node.name in floating else "#c8d3e6"

    objects = [o for o in scene.objects if o.visible]
    if boxes:
        for node in objects:
            px, _ = view.project(node.bounds.corners, w, h)
            for a, b in _EDGES:
                draw.line([tuple(px[a]), tuple(px[b])], fill=color(node), width=2 if node.name in collided | floating else 1)
    if labels:
        used: list[tuple[float, float, float, float]] = []
        for node in objects:
            if node.fixed:
                continue
            px, _ = view.project(np.asarray(node.top_center)[None], w, h)
            _label(draw, node.name, px[0], small, color(node), used, (w, h))
    if labels:
        origin = np.array([44.0, h - 50.0])
        for direction, tint, name in _AXES:
            d = (np.asarray(direction) @ view.matrix[:3, :3])[:2] * (1, -1) * 26
            if np.linalg.norm(d) > 3:
                draw.line([tuple(origin), tuple(origin + d)], fill=tint, width=3)
                draw.text(tuple(origin + d * 1.35), name, fill=tint, font=small, anchor="mm")
    draw.rectangle([0, 0, draw.textlength(title, font=font) + 20, 27], fill=(11, 18, 32, 215))
    draw.text((10, 4), title, fill="#e6edf7", font=font)
    if boxes:
        n = len(report.errors)
        text = f"{n} error{'s' * (n != 1)}, {len(report.issues) - n} warning{'s' * (len(report.issues) - n != 1)}"
        draw.text((w - 10, 4), text, fill="#ff7b7b" if n else "#8ce99a", font=font, anchor="ra")


def _label(draw: ImageDraw.ImageDraw, text: str, at: Array, font: Any, tint: str,
           used: list[tuple[float, float, float, float]], size: tuple[int, int]) -> None:
    """Put a tag above a point, stepping up until it is clear of earlier tags."""
    tw = draw.textlength(text, font=font) + 10
    x = min(max(2.0, float(at[0]) - tw / 2), size[0] - tw - 2)
    y = min(max(30.0, float(at[1]) - 28), size[1] - 20)
    x0, y0 = x, y
    for step in range(1, 60):
        if not any(x < b[2] and x + tw > b[0] and y < b[3] and y + 19 > b[1] for b in used):
            break
        row, side = step % 5, (step // 5 + 1) // 2 * (1 if step // 5 % 2 else -1)  # up first, then sideways
        x = min(max(2.0, x0 + side * (tw + 4)), size[0] - tw - 2)
        y = max(30.0, y0 - 21 * row)
    used.append((x, y, x + tw, y + 19))
    draw.line([(x + tw / 2, y + 19), (float(at[0]), float(at[1]))], fill=tint, width=1)
    draw.rectangle([x, y, x + tw, y + 19], fill=(11, 18, 32, 225), outline=tint)
    draw.text((x + 5, y + 1), text, fill="#eef3fb", font=font)
