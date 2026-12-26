"""Daylight, surfaces, fur, plants and film finish: everything that needs no graphics card."""

import numpy as np
import pytest

import synapse3d as s3d
from synapse3d import characters as ch
from synapse3d import procedural as make
from synapse3d.render.sky import daylight


def test_the_sky_is_blue_at_noon_and_red_at_sunset():
    noon, evening = daylight(60, 0), daylight(3, 0)
    top = noon.sky[20].mean(axis=0)
    assert top[2] > 1.8 * top[0]
    assert noon.sun[2] > 0.6 * noon.sun[0] and evening.sun[2] < 0.25 * evening.sun[0]
    near, away = evening.sky[250, 512 // 2], evening.sky[250, 0]  # the map's middle column looks toward -Z
    assert away.sum() > 2 * near.sum()
    assert np.isfinite(noon.sky).all() and noon.sky.min() >= 0
    assert daylight(-8, 0).sun.max() < 1e-6


def test_set_sun_replaces_itself_and_checks_input(scene):
    a = scene.set_sun(30, 90)
    b = scene.set_sun(10, 0, clouds=0.5)
    assert [x for x in scene.lights if x.name == "sun"] == [b] and a.scene is None
    assert b.forward == pytest.approx((0, -np.sin(np.radians(10)), -np.cos(np.radians(10))), abs=1e-6)
    for bad in (lambda: scene.set_sun(100), lambda: scene.set_sun(20, clouds=2), lambda: scene.set_fog(-1), lambda: scene.set_fog(0.1, height=0)):
        with pytest.raises(s3d.InvalidParameterError):
            bad()
    assert scene.set_fog(0.1).fog and scene.set_fog(0).fog is None


@pytest.mark.parametrize("kind", ["brick", "tiles", "planks", "concrete", "asphalt", "fabric", "leather", "bark", "plaster"])
def test_surfaces_have_relief_and_repeat_without_a_seam(kind):
    m = s3d.Material.surface(kind)
    h = m.texture.height()
    assert m.bump > 0 and h.min() >= 0 and h.max() <= 1 and h.std() > 0.03
    seam = np.abs(h[:, 0] - h[:, -1]).mean(), np.abs(h[0] - h[-1]).mean()
    step = np.abs(np.diff(h, axis=1)).mean(axis=0).max(), np.abs(np.diff(h, axis=0)).mean(axis=1).max()
    assert seam[0] <= 1.1 * step[0] and seam[1] <= 1.1 * step[1]


def test_material_presets_and_mistakes():
    for m in (s3d.Material.skin(), s3d.Material.wax(), s3d.Material.jade(), s3d.Material.velvet(), s3d.Material.car_paint()):
        assert max(m.subsurface, m.sheen, m.coat) > 0
    for bad in (lambda: s3d.Material.surface("cheese"), lambda: s3d.Material(coat=2), lambda: s3d.Material(scatter=0)):
        with pytest.raises(s3d.InvalidParameterError):
            bad()


def test_fur_covers_moves_and_stays_out_of_layout(scene, floor):
    ball = s3d.Sphere(0.3).place_on(floor).add_to(scene)
    ball.scale = (1, 1.5, 0.8)
    ball.place_on(floor)
    before = ball.bounds
    fur = ball.grow_fur(0.05, 5000)
    assert np.allclose(ball.bounds.max, before.max) and scene.inspect().ok
    roots = fur.geometry.positions.reshape(-1, 7, 3)[:, :2].mean(axis=1) / 0.3
    assert np.linalg.norm(roots, axis=1) == pytest.approx(1, abs=0.02)
    world = fur.geometry.positions @ fur.world_matrix[:3, :3].T
    lengths = np.linalg.norm(world.reshape(-1, 7, 3)[:, 6] - world.reshape(-1, 7, 3)[:, :2].mean(axis=1), axis=1)
    assert 0.02 < lengths.mean() < 0.07
    at = fur.world_position
    ball.translate(x=1)
    assert fur.world_position == pytest.approx(np.asarray(at) + (1, 0, 0))
    with pytest.raises(s3d.InvalidParameterError):
        ball.grow_fur(0.01, 1e9)


def test_furry_characters_keep_their_eyes_free(scene, floor):
    fox = ch.Animal("fox").place_on(floor).add_to(scene).furry(density=3000)
    furs = [n for n in fox.walk() if n.kind == "fur"]
    assert len(furs) > 8 and scene.inspect().ok
    eye = fox.face.eyes[0].bounds
    size = eye.size / 2
    for f in furs:
        p = f.geometry.positions @ f.world_matrix[:3, :3].T + f.world_matrix[:3, 3]
        assert ((((p.reshape(-1, 7, 3)[:, 0] - eye.center) / size) ** 2).sum(axis=1) > 0.9).all()


def test_plants(scene):
    for kind in ("oak", "birch", "pine", "autumn", "bare"):
        t = make.tree(4, kind, leaves=300, seed=3)
        assert 3 < t.size[1] < 5.5 and t.bounds.min[1] == pytest.approx(0, abs=0.15)
    hill = make.terrain(4, 0.8, 16)
    g = make.grass(3, 2000, flowers=20, ground=hill, clear=[(0, 0, 0.5)])
    p = g.geometry.positions.reshape(-1, 9, 3)[:, :2].mean(axis=1)
    assert np.hypot(p[:, 0], p[:, 2]).min() > 0.4 and p[:, 1].max() > 0.3
    assert make.rock(0.5).bounds.min[1] == pytest.approx(0, abs=1e-9) and make.rock(0.5).geometry.watertight
    with pytest.raises(s3d.InvalidParameterError):
        make.tree(kind="plastic")


def test_looks():
    ramp = np.repeat(np.linspace(0, 4, 256)[None, :, None], 32, axis=0).repeat(3, axis=2)
    out = s3d.Look.preset("clean", bloom=0).develop(ramp).astype(int)
    assert (np.diff(out[16, :, 1]) >= 0).all() and out[16, 0].max() == 0 and out[16, -1].min() > 230
    gray = s3d.Look(exposure=0, split=0, bloom=0, grain=0, vignette=0).develop(np.full((8, 8, 3), 0.18))
    assert gray[4, 4] == pytest.approx((118, 118, 118), abs=2)  # middle grey stays middle grey
    spot = np.zeros((64, 96, 3))
    spot[32, 48] = 40
    assert s3d.Look(bloom=0.3, grain=0).develop(spot)[32, 58].max() > 5 > s3d.Look(bloom=0, grain=0).develop(spot)[32, 58].max()
    assert (s3d.Look.preset("noir", grain=0).develop(np.random.default_rng(0).random((16, 16, 3))).std(axis=2) < 1).all()
    assert s3d.Look(bars=2.39).develop(np.ones((90, 160, 3)))[5].max() == 0
    for bad in (lambda: s3d.Look.preset("cheap"), lambda: s3d.Look(bloom=3), lambda: s3d.Look(blooom=1)):
        with pytest.raises(s3d.InvalidParameterError):
            bad()
