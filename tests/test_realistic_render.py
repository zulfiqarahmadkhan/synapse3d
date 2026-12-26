"""The path tracer, checked against light levels that can be worked out by hand."""

import numpy as np
import pytest

import synapse3d as s3d

pytestmark = pytest.mark.gpu


def linear(rgb):
    c = np.asarray(rgb, dtype=float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


@pytest.fixture
def bare():
    s = s3d.Scene((96, 72), background="black").set_environment("none")
    s3d.Plane(20, s3d.Material(base_color="#cccccc", roughness=1.0), name="floor").add_to(s)
    s.camera.place_at((0, 3, 0.01)).look_at((0, 0, 0))
    return s


def middle(image):
    return linear(image[32:40, 44:52]).mean()


def test_a_lamp_fades_with_distance(bare):
    lamp = s3d.Light("point", intensity=2).place_at((0, 1, 0)).add_to(bare)
    near = middle(bare.render_image(realistic=True, quality=64))
    lamp.place_at((0, 2, 0))
    far = middle(bare.render_image(realistic=True, quality=64))
    albedo = linear(204)
    assert near == pytest.approx(2 * albedo / np.pi, rel=0.12) and near / far == pytest.approx(4, rel=0.1)


def test_glowing_objects_give_light(bare):
    dark = middle(bare.add(s3d.Light("ambient", intensity=0)).render_image(realistic=True, quality=16))
    s3d.Sphere(0.2, s3d.Material(base_color="black", emissive="white", emissive_intensity=10)).place_at((0.8, 0.8, 0)).set_floating().add_to(bare)
    d2 = 1.28
    expected = 10 * np.pi * 0.04 / d2 * (0.8 / np.sqrt(d2)) * linear(204) / np.pi
    assert dark < 0.001 and middle(bare.render_image(realistic=True, quality=200)) == pytest.approx(expected, rel=0.15)


def test_a_closed_white_room_neither_gains_nor_loses_light(bare):
    bare.remove(bare.find("floor"))
    bare.set_environment("none")
    bare.add(s3d.Light("ambient", intensity=np.pi * 0.5))
    s3d.Sphere(0.5, s3d.Material(base_color="white", roughness=1)).add_to(bare)
    bare.camera.place_at((0, 0, 3)).look_at((0, 0, 0))
    assert middle(bare.render_image(realistic=True, quality=200)) == pytest.approx(0.5, rel=0.06)


def test_shadows_glass_and_mirror(bare):
    bare.add(s3d.Light("directional", intensity=2).place_at((0, 5, 0)).look_at((0, 0, 0)))
    lit = middle(bare.render_image(realistic=True, quality=32))
    block = s3d.Box((1, 0.1, 1), "white").place_at((0, 4, 0)).set_floating().add_to(bare)
    assert middle(bare.render_image(realistic=True, quality=32)) < 0.05 * lit
    block.material = s3d.Material.glass()
    assert 0.4 * lit < middle(bare.render_image(realistic=True, quality=32)) < lit


def test_depth_of_field_blurs_the_background():
    s = s3d.Scene((160, 90), background="black").add_studio_lighting()
    wall = s3d.Plane(6, s3d.Material.checker(scale=0.5)).rotate(x=90).place_at((0, 0, -3)).add_to(s)
    ball = s3d.Sphere(0.3, "red").place_at((0, 0, 2)).set_floating().add_to(s)
    s.camera.place_at((0, 0, 5)).look_at((0, 0, 0))
    sharp, soft = (s.render_image(realistic=True, quality=64, aperture=0.15, focus=f).astype(float) for f in (wall, ball))
    edges = [np.abs(np.diff(i[:20], axis=1)).mean() for i in (sharp, soft)]
    assert edges[1] < 0.6 * edges[0]


def test_same_picture_twice_and_wrong_options(bare, tmp_path):
    a, b = (bare.render_image(tmp_path / "a.png", realistic=True, quality=8) for _ in range(2))
    assert np.array_equal(a, b)
    for bad in ({"quality": "ultra", "realistic": True}, {"aperture": 0.1, "realistic": True}, {"aperture": 0.1, "focus": 2}):
        with pytest.raises(s3d.InvalidParameterError):
            bare.render_image(**bad)


def test_empty_scene_and_changing_shapes_render():
    s = s3d.Scene((96, 64), background="#336699")
    assert np.abs(s.render_image(realistic=True, quality=4).astype(int) - (0x33, 0x66, 0x99)).max() <= 2
    fire = s3d.effects.fire().add_to(s)
    cloth = s3d.Cloth((1, 1), "red", resolution=8).place_at((0, 1, 0)).add_to(s)
    s.simulate_soft(cloth, 0.5, colliders=[])
    s.camera.look_at((0, 0.5, 0))
    frames = [s.render_image(time=t, realistic=r, **({"quality": 8})) if r else s.render_image(time=t) for t in (0, 0.4) for r in (True, False)]
    assert not np.array_equal(frames[0], frames[2]) and not np.array_equal(frames[1], frames[3])
    assert fire.geometry.colors is not None


def test_even_fog_dims_by_the_right_amount():
    s = s3d.Scene((96, 72), background="black").set_environment("none")
    s.add(s3d.Light("ambient", intensity=0))
    s3d.Box((4, 4, 0.1), s3d.Material(base_color="black", emissive="white", emissive_intensity=0.6)).place_at((0, 0, -3)).add_to(s)
    s.camera.place_at((0, 0, 2)).look_at((0, 0, 0))
    clear = middle(s.render_image(realistic=True, quality=16))
    s.set_fog(0.2, height=None, color="black")
    assert middle(s.render_image(realistic=True, quality=16)) == pytest.approx(clear * np.exp(-0.2 * 4.95), rel=0.04)
    s.set_fog(0.2, height=2.0, color="black")  # at eye height 0 the thinner fog is just as dense
    assert middle(s.render_image(realistic=True, quality=16)) == pytest.approx(clear * np.exp(-0.2 * 4.95), rel=0.04)


def test_light_beams_show_only_in_fog():
    s = s3d.Scene((96, 72), background="black").set_environment("none")
    s.add(s3d.Light("spot", intensity=30, cone=12).place_at((0, 3, 0)).look_at((0, 0, 0)))
    s.camera.place_at((0, 1, 5)).look_at((0, 1, 0))
    assert s.render_image(realistic=True, quality=16).max() == 0
    s.set_fog(0.1, None)
    image = s.render_image(realistic=True, quality=64).astype(int)
    assert image[36, 48].min() > 15 and image[36, 5].max() < image[36, 48].min() / 2


def test_white_skin_and_varnish_keep_the_light(bare):
    """In even light a white object of any finish must look like its surroundings: nothing gained, little lost."""
    bare.remove(bare.find("floor"))
    bare.add(s3d.Light("ambient", intensity=np.pi * 0.5))
    ball = s3d.Sphere(0.5).add_to(bare)
    bare.camera.place_at((0, 0, 3)).look_at((0, 0, 0))
    for m, least in ((s3d.Material(base_color="white", roughness=1, subsurface=1, scatter=0.05, scatter_color="white"), 0.40),
                     (s3d.Material(base_color="white", roughness=1, coat=1), 0.45)):
        ball.material = m
        assert least < middle(bare.render_image(realistic=True, quality=200)) < 0.53


def test_light_spreads_through_wax(bare):
    bare.remove(bare.find("floor"))
    bare.add(s3d.Light("directional", intensity=4).place_at((5, 0, 0)).look_at((0, 0, 0)))
    ball = s3d.Sphere(0.5, s3d.Material(base_color="white", roughness=1)).add_to(bare)
    bare.camera.place_at((0, 0, 2.2)).look_at((0, 0, 0))
    hard = bare.render_image(realistic=True, quality=100)[36, 38:46].mean()
    ball.material = s3d.Material(base_color="white", roughness=1, subsurface=1, scatter=0.15, scatter_color="white")
    assert bare.render_image(realistic=True, quality=100)[36, 38:46].mean() > hard + 20


def test_relief_puddles_and_stretched_objects(bare):
    bare.add(s3d.Light("directional", intensity=3).place_at((5, 2, 0)).look_at((0, 0, 0)))
    ground = bare.find("floor")
    bare.camera.place_at((0, 1.2, 0.01)).look_at((0, 0, 0))
    flat = s3d.Material.surface("brick")
    ground.material = flat.with_(bump=0)
    a = bare.render_image(realistic=True, quality=32).astype(float)
    ground.material = flat
    b = bare.render_image(realistic=True, quality=32).astype(float)
    assert np.abs(a - b).mean() > 2
    bare.remove(ground)
    bare.camera.place_at((0, 3, 0.01)).look_at((0, 0, 0))
    white = s3d.Material(base_color="white", roughness=1)
    ball = s3d.Sphere(0.5, white).add_to(bare)
    ball.scale = (1.4, 0.5, 0.8)
    bare.lights[-1].place_at((2, 5, 0)).look_at((0, 0, 0))
    stretched = linear(bare.render_image(realistic=True, quality=100))
    bare.remove(ball)
    shape = ball.geometry
    s3d.Mesh(shape.deformed(shape.positions * (1.4, 0.5, 0.8)), white, "same_shape").add_to(bare)
    built = linear(bare.render_image(realistic=True, quality=100))
    assert built[36, 48].min() > 0.5 and np.abs(stretched - built).mean() < 0.005


def test_motion_blur_smears_only_what_moves():
    s = s3d.Scene((160, 90), fps=10, background="black").add_studio_lighting()
    ball = s3d.Sphere(0.15, "white").place_at((-1, 0.4, 0)).set_floating().add_to(s)
    s3d.Sphere(0.15, "white", name="still").place_at((0, -0.4, 0)).set_floating().add_to(s)
    s.play(ball.animate.move_by((2, 0, 0), 1, ease="linear"))
    s.camera.place_at((0, 0, 4)).look_at((0, 0, 0))
    sharp, soft = (s.render_image(time=0.5, realistic=True, quality=48, shutter=x).astype(float).mean(axis=2) for x in (0, 1))
    assert s.time == 0
    assert (soft[:45] > 5).sum() > 1.3 * (sharp[:45] > 5).sum() and np.abs(soft[45:] - sharp[45:]).mean() < 2


def test_daylight_look_and_fast_renderer(tmp_path):
    s = s3d.Scene((160, 90))
    s.set_sun(25, 30)
    s3d.Plane(20, s3d.Material.surface("asphalt", wet=0.4)).add_to(s)
    s.camera.place_at((0, 1, 5)).look_at((0, 2, 0))
    fast, real = s.render_image(), s.render_image(tmp_path / "a.png", realistic=True, quality=8, look="film")
    assert fast.mean() > 30 and real.mean() > 30 and real[5, 80, 2] > real[5, 80, 0]
    for bad in ({"look": "film"}, {"shutter": 0.5}, {"realistic": True, "look": "nope"}, {"realistic": True, "shutter": 2}):
        with pytest.raises(s3d.InvalidParameterError):
            s.render_image(**bad)
