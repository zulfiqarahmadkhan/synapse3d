"""One short clip for each family of features, joined into a single video.

Run: python examples/tour.py [output folder] [scene names]
To save time, film scenes in separate runs and finish with the name "join".
"""

import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np

import synapse3d as s3d
from synapse3d import characters as ch
from synapse3d import effects as fx

SIZE, FPS = (1280, 720), 24


def stage(background=("#0b1220", "#1e2b45"), floor="#24324d") -> tuple[s3d.Scene, s3d.Plane]:
    scene = s3d.Scene(SIZE, FPS, background=background).add_studio_lighting()
    return scene, s3d.Plane(40, s3d.Material.matte(floor), name="floor").add_to(scene)


def title(scene: s3d.Scene, text: str, at: tuple[float, float, float], size: float = 0.3) -> None:
    s3d.Text3D(text, size, 0.03, s3d.Material(base_color="white", emissive="#8899bb")).place_at(at).set_floating().add_to(scene)


def characters() -> s3d.Scene:
    scene, floor = stage(("#8ecbf5", "#eef8e8"), "#8fbf6b")
    girl = ch.Human(shirt="tomato", skin="#8d5a3a", hair="#20140f", long_hair=True, name="girl").place_at((-3, 0, 0)).add_to(scene)
    fox, panda = ch.Animal("fox").place_at((0.4, 0, 0)).add_to(scene), ch.Animal("panda").place_at((1.7, 0, -0.3)).add_to(scene)
    rabbit = ch.Animal("rabbit").place_at((3.2, 0, 0.4)).add_to(scene)
    elephant = ch.Elephant().place_at((0.5, 0, -7)).add_to(scene)
    fx.confetti((6, 3), 300).add_to(scene)
    scene.play(girl.walk_to((-0.9, 0, 0.2), 2))
    scene.play(rabbit.walk_to((2.6, 0, 1), 1.6), at=0)
    scene.play(fox.look_toward((-2, 1.3, 0.2)), at=0)
    scene.parallel([girl.turn_to((-0.9, 0, 5)), fox.look_toward(None)], at=2)
    scene.parallel([girl.wave(2), girl.feel("happy"), fox.feel("joy"), fox.jump(0.35), panda.nod(3, 1.5), elephant.wave(2)], at=2.5)
    scene.film([s3d.Shot(2, (-1, 1.1, 3.6), girl, follow=None, fov=38), s3d.Shot(2.6, (0.6, 1.5, 7), (0.6, 1.3, 0), to_eye=(0.6, 1.8, 8.5), fov=36)])
    return scene


def soft_bodies() -> s3d.Scene:
    scene, floor = stage()
    ball = s3d.Sphere(0.45, "gold").place_on(floor, offset=(-1.7, 0)).add_to(scene)
    sheet = s3d.Cloth((1.6, 1.6), "#e11d48", resolution=30, name="sheet").place_at((-1.7, 1.3, 0)).add_to(scene)
    flag = s3d.Cloth((1.4, 0.8), "#38bdf8", upright=True, resolution=24, name="flag").place_at((0.4, 1.6, 0)).add_to(scene)
    s3d.Cylinder(0.025, 2.1, "silver").place_on(floor, offset=(-0.33, 0)).add_to(scene)
    jelly = s3d.Sphere(0.35, s3d.Material(base_color="#34d399", roughness=0.15), name="jelly", segments=40).place_at((2.2, 1.6, 0)).add_to(scene)
    scene.simulate_soft(sheet, 4, colliders=[ball, floor], at=0)
    scene.simulate_soft(flag, 4, pins=["left"], wind=(7, 0, 2), colliders=[], at=0)
    scene.simulate_soft(jelly, 4, pressure=1, stretch=0.75, colliders=[floor], at=0)
    title(scene, "cloth, wind and jelly", (0.2, 2.45, -0.6))
    scene.film([s3d.Shot(4, (-0.8, 1.5, 5.2), (0.2, 1.15, 0), to_eye=(1.2, 1.5, 5.2), fov=42)])
    return scene


def mathematics() -> s3d.Scene:
    scene = s3d.Scene(SIZE, FPS, background=("#0b1220", "#1e2b45")).add_studio_lighting()
    flat = s3d.Axes((-4, 4), (-1.5, 1.5), size=(2.6, 1.5, 1)).place_at((-1.6, 0.9, 0)).add_to(scene)
    wave = flat.plot(np.sin)
    formula = s3d.Formula(r"f(x) = \sum_{n=0}^{\infty} \frac{(-1)^n x^{2n+1}}{(2n+1)!}", 0.17).place_at((-1.6, 2.15, 0)).set_floating().add_to(scene)
    solid = s3d.Axes((-3, 3), (-1, 1), (-3, 3), size=(2, 0.9, 2)).place_at((1.6, 1.0, 0)).rotate(y=-25).add_to(scene)
    hill = solid.surface(lambda x, z: np.cos(np.hypot(x, z) * 1.8) * np.exp(-0.15 * (x * x + z * z)))
    counter = s3d.Counter(0, size=0.3, suffix=" points").place_at((1.6, 2.15, 0)).set_floating().add_to(scene)
    scene.parallel([formula.animate.reveal(1.5), wave.animate.reveal(2), hill.animate.reveal(2, axis="x"), counter.count_to(3600, 2.2)])
    scene.play(wave.animate.morph_to(flat.plot(lambda x: np.sin(x) + np.sin(3 * x) / 3, name="target").set_ghost(), 1.2), at=2.3)
    scene.find("target").visible = False
    scene.film([s3d.Shot(4, (0, 1.6, 5.4), (0, 1.35, 0), to_eye=(0.7, 1.8, 5.1), fov=37)])
    return scene


def shapes_and_data() -> s3d.Scene:
    scene, floor = stage()
    drop = (s3d.SDF.sphere(0.3).blend(s3d.SDF.sphere(0.2, (0.35, 0.15, 0)), s3d.SDF.sphere(0.17, (-0.3, 0.25, 0.1)), softness=0.2)
            .mesh(56, "tomato", "drop").place_at((-2.2, 0.8, 0)).set_floating().add_to(scene))
    ring = s3d.Torus(0.32, 0.12, "gold").rotate(x=60)
    scene.play(drop.animate.morph_to(ring, 1.8), at=0.6)
    s3d.Box((0.35, 1.3, 0.35), "#38bdf8").twist(200).place_on(floor, offset=(-0.95, 0)).add_to(scene)
    s3d.Sphere(0.42).displace(0.12, scale=0.25).color_by("y", "terrain").place_at((0.15, 0.8, 0)).set_floating().add_to(scene)
    seeds = np.random.default_rng(1).uniform(-0.55, 0.55, (70, 3))
    flow = s3d.streamlines(lambda p: np.column_stack([-p[:, 2], 0.25 + 0 * p[:, 0], p[:, 0]]), seeds, length=1.0, radius=0.008)
    flow.place_at((1.4, 0.85, 0)).set_floating().add_to(scene)
    cloud = s3d.PointCloud.from_mesh(s3d.Torus(0.36, 0.15), 2500).color_by("x", "coolwarm").to_mesh(0.011)
    cloud.rotate(x=55).place_at((2.6, 0.8, 0)).set_floating().add_to(scene)
    scene.play(flow.animate.rotate_by((0, 180, 0), 4, ease="linear"), at=0)
    scene.play(cloud.animate.rotate_by((0, 180, 0), 4, ease="linear"), at=0)
    title(scene, "sculpted shapes and data", (0.2, 1.75, -0.6))
    scene.film([s3d.Shot(4, (-0.6, 1.3, 5.6), (0.2, 0.9, 0), to_eye=(1.0, 1.3, 5.6), fov=42)])
    return scene


def weather() -> s3d.Scene:
    scene, floor = stage(("#22304a", "#7d8fa6"), "#4c6b4a")
    umbrella = s3d.Sphere(0.75, "crimson").subtract(s3d.Sphere(0.72), s3d.Box(2).translate(y=-1.15)).place_at((-0.9, 1.35, 0)).set_floating().add_to(scene)
    mouse = ch.Animal("mouse").place_at((-0.95, 0, 0)).add_to(scene)
    fx.rain((9, 5), 900, shelters=[umbrella]).add_to(scene)
    fire = fx.fire((1.3, 0, 0), 0.7).add_to(scene)
    fx.smoke((1.3, 0.7, 0), 1.8).add_to(scene)
    glow = s3d.Light("point", "#ff9a3c", 3).place_at((1.3, 0.6, 0.5)).add_to(scene)
    glow.add_updater(lambda n, t: setattr(n, "intensity", 2.5 + 0.7 * np.sin(17 * t) * np.sin(7.3 * t)))
    fx.Water((9, 3), 0.05, 1.1).place_at((0, 0.07, 2.9)).add_to(scene)
    scene.play(mouse.look_toward(fire), at=0.5)
    scene.play(mouse.feel("happy"), at=0.5)
    scene.film([s3d.Shot(4, (0.1, 1.2, 5.6), (0.2, 0.75, 0), to_eye=(0.1, 1.0, 4.4), fov=40)])
    return scene


def realistic() -> s3d.Scene:
    scene, floor = stage(("#1b2436", "#64748b"), "#cbd5e1")
    s3d.Sphere(0.42, s3d.Material.glass(), name="glass").place_on(floor, offset=(-0.95, 0.35)).add_to(scene)
    s3d.Sphere(0.42, s3d.Material(base_color="white", metallic=1, roughness=0.03), name="mirror").place_on(floor, offset=(0.05, -0.2)).add_to(scene)
    s3d.Sphere(0.42, s3d.Material.metal("gold"), name="gold").place_on(floor, offset=(1.05, 0.3)).add_to(scene)
    s3d.Box(0.3, "tomato").place_on(floor, offset=(-0.4, 1.0)).rotate(y=25).add_to(scene)
    s3d.Sphere(0.13, s3d.Material.glow("#38bdf8", 6), name="bulb").place_on(floor, offset=(0.5, 0.95)).add_to(scene)
    scene.film([s3d.Shot(3, (-1.4, 1.1, 4.0), (0, 0.4, 0.2), to_eye=(1.2, 1.1, 4.0), fov=38)])
    return scene


SCENES = {"characters": characters, "soft": soft_bodies, "maths": mathematics, "shapes": shapes_and_data, "weather": weather, "realistic": realistic}


def main(folder: Path, only: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in [n for n in only if n != "join"] or ([] if only else SCENES):
        real = name == "realistic"
        SCENES[name]().render_video(folder / f"tour_{name}.mp4", realistic=real, quality=48 if real else "draft")
    clips = [folder / f"tour_{name}.mp4" for name in SCENES]
    if not only or "join" in only:
        listing = folder / "tour.txt"
        listing.write_text("".join(f"file '{c.name}'\n" for c in clips))
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-i", str(listing), "-c", "copy", str(folder / "tour.mp4")], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output"), sys.argv[2:])
