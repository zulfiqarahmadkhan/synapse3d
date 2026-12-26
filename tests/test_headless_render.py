"""Rendering tests. They need any WebGPU adapter; a software one (lavapipe, WARP) is enough."""

import os
import subprocess
import sys

import imageio.v3 as iio
import numpy as np
import pytest
from PIL import Image

import synapse3d as s3d
from synapse3d.render.engine import list_adapters

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not list_adapters() and not os.environ.get("SYNAPSE3D_REQUIRE_GPU"),
                                                  reason="no WebGPU adapter")]


def centroid(mask):
    y, x = np.nonzero(mask)
    return np.array([x.mean() + 0.5, y.mean() + 0.5])


def glow(color):
    return s3d.PBRMaterial(base_color="black", emissive=color, roughness=1)


def test_objects_appear_where_the_camera_model_says():
    scene = s3d.Scene((320, 200), background="black").set_environment("none")
    scene.camera.place_at((1, 1.5, 4)).look_at((0, 0.2, 0))
    red = s3d.Sphere(0.15, glow("red"), "r").place_at((1, 0.5, 0)).add_to(scene)
    green = s3d.Sphere(0.15, glow("lime"), "g").place_at((-0.8, 1, -1)).add_to(scene)
    im = scene.render_image().astype(int)
    assert im.shape == (200, 320, 3)
    for ball, k in ((red, 0), (green, 1)):
        px, _ = scene.camera.project(np.asarray(ball.center)[None], 320, 200)
        np.testing.assert_allclose(centroid(im[..., k] > 100), px[0], atol=1.0)


def test_depth_order_and_opacity():
    scene = s3d.Scene((160, 90), background="black").set_environment("none")
    scene.camera.place_at((0, 0, 5)).look_at((0, 0, 0))
    s3d.Box(1, glow("red"), "back").place_at((0, 0, -2)).add_to(scene)
    front = s3d.Box(0.6, glow("blue"), "front").add_to(scene)
    r, _, b = scene.render_image()[45, 80].astype(int)
    assert b > 200 and r < 30
    front.opacity = 0.5
    r, _, b = scene.render_image()[45, 80].astype(int)
    assert r > 60 and b > 60


def test_shadow_falls_under_a_floating_box(scene, floor):
    floor.with_material(s3d.PBRMaterial.matte("#cccccc"))
    scene.camera.place_at((0, 6, 0.01)).look_at((0, 0, 0))
    lit = scene.render_image().astype(int).sum(axis=2)
    box = s3d.Box((1, 0.2, 1), name="b").place_at((0, 1.5, 0)).add_to(scene)
    dark = scene.render_image().astype(int).sum(axis=2)
    key = scene.find("key_light").forward
    spot = box.world_position + key * (1.5 / -key[1])
    px, _ = scene.camera.project(spot[None], 320, 180)
    x, y = px[0].astype(int)
    assert dark[y, x] < 0.8 * lit[y, x]
    assert dark[20, 20] == pytest.approx(lit[20, 20], rel=0.02)


def test_environment_is_not_mirrored(tmp_path):
    pano = np.zeros((64, 128, 3), np.uint8)
    pano[:, 64:] = (255, 0, 0)  # right half: +X
    pano[:, :64] = (0, 0, 255)  # left half: -X
    Image.fromarray(pano).save(tmp_path / "pano.png")
    scene = s3d.Scene((160, 160), background="black").set_environment(tmp_path / "pano.png")
    s3d.Light("ambient", intensity=0).add_to(scene)
    scene.camera.place_at((0, 0, 3)).look_at((0, 0, 0))
    s3d.Sphere(0.8, s3d.PBRMaterial.metal("chrome")).add_to(scene)
    im = scene.render_image().astype(int)
    assert im[80, 115, 0] > im[80, 115, 2] + 50  # the right side of a mirror ball reflects +X
    assert im[80, 45, 2] > im[80, 45, 0] + 50


def test_diagnostic_sheet(scene, floor, tmp_path):
    s3d.Box(0.5, name="ok").place_on(floor).add_to(scene)
    s3d.Box(0.5, name="floating").place_at((1, 1, 0)).add_to(scene)
    im = scene.render_diagnostic(tmp_path / "sheet.png")
    assert im.shape == (906, 1606, 3) and (tmp_path / "sheet.png").stat().st_size > 10000
    assert all(t.std() > 5 for t in (im[:450, :800], im[:450, 806:], im[456:, :800], im[456:, 806:]))


@pytest.mark.parametrize("ext", ["mp4", "webm", "gif"])
def test_video_has_the_right_frames_and_colours(ext, tmp_path):
    scene = s3d.Scene((128, 96), fps=10, background="#3366cc").set_environment("none")
    ball = s3d.Sphere(0.3, glow("red"), "b").place_at((-1, 0, 0)).add_to(scene)
    scene.camera.place_at((0, 0, 4)).look_at((0, 0, 0))
    scene.play(ball.animate.move_to((1, 0, 0), 1, "linear"))
    seen = []
    path = scene.render_video(tmp_path / f"v.{ext}", progress=lambda i, n: seen.append((i, n)))
    frames = iio.imread(path)
    assert frames.shape[:3] == (10, 96, 128) and seen[-1] == (10, 10)
    np.testing.assert_allclose(frames[0][5, 5][:3], (0x33, 0x66, 0xCC), atol=8)
    xs = [centroid((f[..., 0].astype(int) - f[..., 2]) > 60)[0] for f in frames]
    assert (np.diff(xs) > 1).all()


def test_rendering_is_repeatable_and_leaves_time_alone(scene, floor):
    b = s3d.Box(0.5, name="b").place_on(floor).add_to(scene)
    scene.play(b.animate.move_by((1, 0, 0), 1))
    first = scene.render_image(time=0.7)
    scene.render_image(time=0.1)
    np.testing.assert_array_equal(first, scene.render_image(time=0.7))
    assert scene.time == 0


def test_strict_video_refuses_a_broken_scene(scene, floor, tmp_path):
    s3d.Box(1, name="b").place_at((0, 3, 0)).add_to(scene)
    with pytest.raises(s3d.SynapseError, match="floats"):
        scene.render_video(tmp_path / "v.mp4", duration=0.2, strict=True)
    with pytest.raises(s3d.InvalidParameterError):
        scene.render_video(tmp_path / "v.mp4")


def run(code, **env):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, **env}, timeout=100)


@pytest.mark.skipif(not any("CPU" in a for a in list_adapters()), reason="no software adapter")
def test_software_rendering(tmp_path):
    code = ("import synapse3d as s3d; s=s3d.Scene((160,90)).add_studio_lighting(); f=s3d.Plane(5).add_to(s);"
            "s3d.Box(1,s3d.Material.wood(),'b').place_on(f).add_to(s); im=s.render_image(); assert im.std()>10; print('ok')")
    r = run(code, SYNAPSE3D_ADAPTER="cpu")
    assert r.stdout.strip().endswith("ok"), r.stderr[-2000:]


def test_unknown_adapter_is_explained():
    r = run("import synapse3d as s3d\ntry: s3d.Scene().render_image()\nexcept s3d.RenderBackendError as e: print(e.details)",
            SYNAPSE3D_ADAPTER="voodoo2")
    assert "adapters" in r.stdout, r.stderr[-2000:]


def test_sky_and_lights_can_change_between_frames():
    scene = s3d.Scene(resolution=(64, 64), background=("white", "white"))
    sun = s3d.Light("directional", intensity=3.0)
    scene.add(sun, s3d.Sphere(0.4, "white"))
    scene.camera.place_at((0, 0, 3)).look_at((0, 0, 0))
    day = scene.render_image().astype(int)
    scene.background, sun.intensity, scene.environment_intensity = ("black", "black"), 0.2, 0.05
    night = scene.render_image().astype(int)
    assert day[2, 2].min() > 240 and night[2, 2].max() < 15
    assert night[32, 32].mean() < day[32, 32].mean() - 60
