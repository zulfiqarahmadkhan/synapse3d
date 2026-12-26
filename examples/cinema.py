"""Two film-like shots with the realistic renderer: a misty forest morning and a wet street at night.

Run: python examples/cinema.py [output folder] [forest] [street]
Each frame takes a few seconds on a gaming graphics card.
"""

import sys
from pathlib import Path

import synapse3d as s3d
from synapse3d import Look
from synapse3d import characters as ch
from synapse3d import effects as fx
from synapse3d import procedural as make

M = s3d.Material
SIZE, FPS = (960, 540), 24


def forest() -> s3d.Scene:
    scene = s3d.Scene(SIZE, FPS)
    scene.set_sun(elevation=17, azimuth=152, haze=2, clouds=0.35, intensity=1.25).softness = 0.6
    scene.set_fog(0.045, height=4, glow=0.55)
    s3d.Plane(160, M.noise("#2f3018", "#4b4a26")).add_to(scene)
    make.grass((13, 13), 130_000, flowers=260, seed=2).place_at((0, 0, -1.5)).add_to(scene)
    spots = [("oak", 2.6, -4.2), ("oak", -3.4, -5.0), ("birch", 5.0, -5.8), ("pine", 0.6, -9.0), ("oak", -6.6, -8.0), ("pine", -2.4, -11.5),
             ("autumn", 4.0, -10.5), ("pine", 7.5, -12.0), ("oak", -9.5, -13.0)]
    for i, (kind, x, z) in enumerate(spots):
        make.tree(5.5 + (i * 37 % 5) * 0.5, kind, 9000, seed=i).place_at((x, 0, z)).add_to(scene)
    make.rock(0.9, 1).place_at((1.75, -0.05, -1.0)).add_to(scene)
    make.rock(0.5, 4).place_at((2.4, -0.03, -0.5)).add_to(scene)
    fox = ch.Animal("fox").place_at((-1.7, 0, -1.3)).facing((0.5, 0, 0.5)).add_to(scene).furry()
    mouse = ch.Animal("mouse").place_at((0.95, 0, 0.15)).facing((0.4, 0, 4)).add_to(scene).furry(0.016, 90_000)
    # a soft reflector, as on a film set, brightens the faces that look away from the sun
    s3d.Box((3, 1.6, 0.05), M.glow("#ffe2bd", 2.2), name="reflector").place_at((-0.5, 2.4, 6.5)).set_floating().add_to(scene)
    scene.play(fox.walk_to((-0.4, 0, 0.1), 2.4), at=0)
    scene.play(mouse.look_toward(fox), at=0.3)
    scene.play(mouse.feel("happy"), at=0.8)
    scene.parallel([mouse.wave(1.3), fox.look_toward(mouse), fox.feel("happy")], at=2.2)
    scene.film([s3d.Shot(3.6, (-0.3, 0.75, 4.1), (0.1, 0.85, 0), to_eye=(0.35, 0.95, 3.4), fov=36)])
    return scene


def street() -> s3d.Scene:
    scene = s3d.Scene(SIZE, FPS, background=("#05070d", "#101522")).set_environment("none")
    scene.add(s3d.Light("ambient", "#8fa8d8", 0.16))
    scene.set_fog(0.05, height=6, color="#dfe8ff", glow=0.4)
    s3d.Plane(60, M.surface("asphalt", wet=0.47)).add_to(scene)
    for side in (-1, 1):
        s3d.Box((0.3, 7, 26), M.surface("brick")).place_at((3.4 * side, 3.5, -8)).add_to(scene)
        s3d.Box((0.9, 0.14, 26), M.surface("concrete")).place_at((2.8 * side, 0.07, -8)).add_to(scene)
    s3d.Box((8, 7, 0.3), M.surface("brick")).place_at((0, 3.5, -16)).add_to(scene)
    signs = [("OPEN", "#ff2d6f", -2.1, 2.05, -3.4), ("HOTEL", "#25d5ff", 2.0, 2.75, -4.6), ("CAFE", "#ffb02e", -2.0, 2.5, -8.2), ("JAZZ", "#a855f7", 2.0, 2.0, -9.4)]
    for text, color, x, y, z in signs:  # they hang over the street
        s3d.Text3D(text, 0.55, 0.05, M.glow(color, 10), name=text).place_at((x, y, z)).set_floating().add_to(scene)
        s3d.Box((1.9, 0.8, 0.06), M(base_color="#15161a", roughness=0.4), name=f"board_{text}").place_at((x, y, z - 0.07)).set_floating().add_to(scene)
    scene.add(s3d.Light("spot", "#cfe0ff", 160, cone=32, name="backlight").place_at((0.4, 5.5, -13)).look_at((0, 0, -3)))
    scene.add(s3d.Light("spot", "#ffd7a8", 14, cone=30, name="key").place_at((-1.6, 3.2, 2.0)).look_at((0, 1.2, -3.5)))
    for i, (x, z) in enumerate(((2.55, -1.6), (-2.55, -6.0), (2.55, -11.0))):
        s3d.Cylinder(0.05, 3.6, M.metal("iron"), f"post_{i}").place_at((x, 1.8, z)).add_to(scene)
        s3d.Sphere(0.14, M.glow("#ffd9a0", 14), name=f"lamp_{i}").place_at((x, 3.7, z)).set_floating().add_to(scene)
    walker = ch.Human(shirt="#c01f3c", trousers="#1f2937", shoes="#3b2618", hair="#1b120d", long_hair=True, name="walker").place_at((0.35, 0, -6.6)).add_to(scene)
    walker.skin.material = M(roughness=0.55, sheen=0.3)
    scene.play(walker.walk_to((-0.15, 0, -2.2), 3.6), at=0)
    rain = fx.rain((5.4, 11), 1100, height=8, length=0.3, center=(0, 0, -5.6)).add_to(scene)
    drops, splashes = rain.children
    drops.material = splashes.material = M(base_color="white", roughness=0.1, opacity=0.16)
    scene.film([s3d.Shot(3.6, (0.55, 0.42, 2.4), (0, 1.25, -5), to_eye=(0.15, 0.5, 1.5), fov=42)])
    return scene


SHOTS = {"forest": (forest, "warm", 0.0), "street": (street, Look.preset("blockbuster", exposure=1.2, bloom=0.1), 0.0)}


def main(folder: Path, only: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in only or list(SHOTS):
        build, look, aperture = SHOTS[name]
        build().render_video(folder / f"cinema_{name}.mp4", realistic=True, quality=40, look=look, shutter=0.5, aperture=aperture)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output"), sys.argv[2:])
