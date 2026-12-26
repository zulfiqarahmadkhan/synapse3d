"""Still images and video files."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from ..core import math3d as m3
from ..core.errors import ExportError, InvalidParameterError, RenderBackendError, SpatialCollisionError

if TYPE_CHECKING:
    from ..core.scene import Scene


def output_path(path: str | Path, allowed: tuple[str, ...]) -> Path:
    """Check the extension and create the folder."""
    out = Path(path)
    if out.suffix.lower() not in allowed:
        raise ExportError(f"Unsupported file type '{out.suffix}'.", suggestion=f"Use one of {list(allowed)}.")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(f"Cannot create the folder '{out.parent}': {exc}", suggestion="Choose a writable folder.") from exc
    return out


def painter(scene: Scene, realistic: bool, quality: str | int, aperture: float, focus: Any, look: Any = None,
            shutter: float = 0.0) -> Callable[[], np.ndarray]:
    """Function that draws the scene at its current time with the fast or the realistic renderer."""
    w, h = scene.resolution
    if not realistic:
        if aperture or focus is not None:
            raise InvalidParameterError("Depth of field needs realistic=True.", suggestion="Add realistic=True, or leave out aperture and focus.")
        if look is not None or shutter:
            raise InvalidParameterError("Looks and motion blur need realistic=True.", suggestion="Add realistic=True, or leave out look and shutter.")
        return lambda: scene.renderer.draw(scene.renderer.camera_view(), w, h)
    from .grade import pick
    from .pathtrace import Lens, count_samples, tracer

    if aperture and focus is None:
        raise InvalidParameterError("An aperture needs something to focus on.", suggestion="Pass focus=<object, point or distance>.")
    samples, lens = count_samples(quality), Lens(m3.number(aperture, "aperture", minimum=0), focus)
    style, open_ = pick(look), m3.number(shutter, "shutter", minimum=0, maximum=1)
    return lambda: tracer().draw(scene, w, h, samples, lens=lens, look=style, shutter=open_)


def render_image(scene: Scene, path: str | Path | None, time: float | None, realistic: bool = False, quality: str | int = "good",
                 aperture: float = 0.0, focus: Any = None, look: Any = None, shutter: float = 0.0) -> np.ndarray:
    """Render the camera view at ``time`` without changing the scene's current time."""
    out = output_path(path, (".png", ".jpg", ".jpeg", ".webp")) if path is not None else None
    draw = painter(scene, realistic, quality, aperture, focus, look, shutter)
    before = scene.time
    try:
        scene.evaluate(before if time is None else time)
        image = draw()
    finally:
        scene.evaluate(before)
    if out is not None:
        Image.fromarray(image).save(out)
    return image


def render_video(scene: Scene, path: str | Path, duration: float | None, start: float,
                 progress: Callable[[int, int], None] | None, crf: int, strict: bool, realistic: bool = False,
                 quality: str | int = "draft", aperture: float = 0.0, focus: Any = None, look: Any = None, shutter: float = 0.0) -> Path:
    """Render frame by frame and stream to the encoder, so memory use does not grow with length."""
    out = output_path(path, (".mp4", ".webm", ".gif"))
    start = m3.number(start, "start", minimum=0)
    if duration is None:
        duration = scene.duration - start
        if duration <= 0:
            raise InvalidParameterError("Nothing is animated, so the video has no length.",
                                        suggestion="Schedule an action with scene.play(...) or pass duration=.")
    duration = m3.number(duration, "duration", above=0)
    w, h = scene.resolution
    if out.suffix.lower() != ".gif" and (w % 2 or h % 2):
        raise InvalidParameterError("Video width and height must be even.", resolution=(w, h),
                                    suggestion=f"Use resolution=({w + w % 2}, {h + h % 2}).")
    if strict:
        report = scene.inspect_timeline()
        if not report.ok:
            raise SpatialCollisionError("The scene has layout errors, so it was not rendered.",
                                        issues=[f"t={i.time:g}s {i.message}" for i in report.errors],
                                        suggestion="Fix the listed issues, or render with strict=False.")
    draw = painter(scene, realistic, quality, aperture, focus, look, shutter)
    total = max(1, round(duration * scene.fps))
    before = scene.time

    def frames() -> Iterator[np.ndarray]:
        for i in range(total):
            scene.evaluate(start + i / scene.fps)
            yield draw()
            if progress is not None:
                progress(i + 1, total)

    try:
        if out.suffix.lower() == ".gif":
            images = [Image.fromarray(f).quantize(256) for f in frames()]
            images[0].save(out, save_all=True, append_images=images[1:], duration=1000 / scene.fps, loop=0)
        else:
            _encode(out, frames(), w, h, scene.fps, crf)
    finally:
        scene.evaluate(before)
    return out


def _encode(out: Path, frames: Iterator[np.ndarray], w: int, h: int, fps: int, crf: int) -> None:
    import imageio_ffmpeg

    webm = out.suffix.lower() == ".webm"
    extra = ["-crf", str(int(m3.number(crf, "crf", minimum=0, maximum=51)))]
    extra += ["-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4"] if webm else ["-preset", "medium", "-movflags", "+faststart"]
    # sRGB pixels to correctly tagged BT.709 video, so colours match the still images
    extra += ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709",
              "-color_trc", "bt709"]
    writer = imageio_ffmpeg.write_frames(str(out), (w, h), fps=fps, codec="libvpx-vp9" if webm else "libx264",
                                         pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1, quality=None,
                                         output_params=extra)
    try:
        writer.send(None)
        for frame in frames:
            writer.send(frame)
    except (OSError, RuntimeError) as exc:
        raise RenderBackendError(f"The video encoder failed: {exc}",
                                 suggestion="Check that the folder is writable and the disk is not full.") from exc
    finally:
        writer.close()
