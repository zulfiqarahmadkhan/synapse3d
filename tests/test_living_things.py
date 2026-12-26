"""Changing shapes, bones, cloth, characters, effects and camera shots."""

import numpy as np
import pytest

import synapse3d as s3d
from synapse3d import characters as ch
from synapse3d import effects as fx


def moved(scene, node, times):
    out = []
    for t in times:
        scene.evaluate(t)
        out.append(node.geometry.positions.copy())
    return out


def test_deform_color_morph_and_reveal(scene):
    box = s3d.Box(1, "red").add_to(scene)
    scene.play(box.animate.deform(lambda p, t: p * (1 + t), 1))
    scene.play(box.animate.color_to("blue", 1), at=0)
    scene.evaluate(1)
    assert box.size == pytest.approx((2, 2, 2)) and box.material.base_color == pytest.approx((0, 0, 1))
    target = s3d.Sphere(0.4, "gold")
    m = s3d.Box(0.5).add_to(scene)
    scene.play(m.animate.morph_to(target, 1), at=0)
    scene.evaluate(0.98)
    assert np.linalg.norm(m.geometry.positions, axis=1) == pytest.approx(0.4, abs=0.02)
    scene.evaluate(1)
    assert m.geometry is target.geometry and m.material is target.material
    line = s3d.Curve([(0, 0, 0), (1, 0, 0), (2, 0, 0)], 0.01).add_to(scene)
    scene.play(line.animate.reveal(1, ease="linear"), at=0)
    scene.evaluate(0.5)
    assert line.bounds.max[0] == pytest.approx(1, abs=0.02)


def test_any_frame_can_be_drawn_first(scene, floor):
    fox = ch.Animal("fox").place_on(floor).add_to(scene)
    scene.play(fox.walk_to((1, 0, 1), 2))
    cloth = s3d.Cloth((0.6, 0.6), resolution=8).place_at((0, 1, 0)).add_to(scene)
    scene.simulate_soft(cloth, 1.0, at=0)
    drops = fx.rain(2, 30).add_to(scene).children[0]
    a = [moved(scene, cloth, [t])[0] for t in (0.7, 0.2)], fox.head.world_matrix, moved(scene, drops, [0.5])[0]
    scene.evaluate(2)
    b = [moved(scene, cloth, [t])[0] for t in (0.7, 0.2)], fox.head.world_matrix, moved(scene, drops, [0.5])[0]
    assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1]) and np.array_equal(a[2], b[2])


@pytest.fixture
def arm(scene):
    mesh = s3d.SDF.capsule((0, 0, 0), (0, 1, 0), 0.1).mesh(40, name="arm").add_to(scene)
    return s3d.Rig(mesh, {"up": ((0, 0, 0), (0, .5, 0)), "low": ((0, .5, 0), (0, 1, 0), "up")})


def test_rig_bends_without_collapsing(scene, arm):
    assert arm.weights.sum(axis=1) == pytest.approx(1)
    before = arm.mesh.geometry.volume
    arm.pose({"low": (0, 0, -90)})
    assert arm.tip("low") == pytest.approx((0.5, 0.5, 0), abs=1e-6)
    assert arm.mesh.bounds.max[0] == pytest.approx(0.6, abs=0.03)
    assert s3d.Mesh(arm.mesh.geometry).mass_properties().volume == pytest.approx(before, rel=0.12)
    arm.pose({"low": (0, 170, 0)})  # a full twist must not pinch the joint
    p = arm.mesh.geometry.positions
    ring = p[np.abs(p[:, 1] - 0.5) < 0.03]
    assert np.hypot(ring[:, 0], ring[:, 2]).min() > 0.07


def test_rig_reach_and_hold(scene, arm):
    ball = s3d.Sphere(0.05).add_to(scene)
    arm.hold(ball, "low")
    scene.play(arm.reach_for("low", (0.5, 0.4, 0.3), 1))
    scene.evaluate(1)
    assert arm.tip("low") == pytest.approx((0.5, 0.4, 0.3), abs=0.005)
    assert ball.world_position == pytest.approx((0.5, 0.4, 0.3), abs=0.005)
    with pytest.raises(s3d.IKTargetUnreachableError):
        scene.play(arm.reach_for("low", (5, 0, 0)))
    with pytest.raises(s3d.InvalidParameterError):
        arm.pose({"knee": (0, 0, 0)})


def test_cloth_drapes_and_pins_hold(scene, floor):
    ball = s3d.Sphere(0.3).place_on(floor).add_to(scene)
    cloth = s3d.Cloth((1, 1), resolution=16).place_at((0, 0.8, 0)).add_to(scene)
    scene.simulate_soft(cloth, 1.5)
    scene.evaluate(1.5)
    p = cloth.geometry.positions + (0, 0.8, 0)
    assert np.linalg.norm(p - ball.center, axis=1).min() > 0.295 and p[:, 1].min() > -0.005 and p[:, 1].max() < 0.65
    flag = s3d.Cloth((1, 0.6), upright=True, resolution=12, name="flag").place_at((3, 2, 0)).add_to(scene)
    scene.simulate_soft(flag, 1.0, pins=["left"], wind=(5, 0, 0), at=0)
    scene.evaluate(0)
    held = flag.geometry.positions[:, 0] < -0.499
    a, b = moved(scene, flag, [0, 1])
    assert np.allclose(a[held], b[held]) and not np.allclose(a[~held], b[~held])
    with pytest.raises(s3d.InvalidParameterError):
        scene.simulate_soft(flag, pins=["middle"], at=5)


def test_rope_keeps_its_length_and_jelly_its_volume(scene, floor):
    rope = s3d.Rope((-0.5, 2, 0), (0.5, 2, 0), slack=0.2, segments=20).add_to(scene)
    scene.simulate_soft(rope, 2.0, pins=["start", "end"], at=0)
    scene.evaluate(2)
    v = rope.geometry.welded[0]
    middle = np.array([v[i * 8:(i + 1) * 8].mean(axis=0) for i in range(21)])
    assert np.linalg.norm(np.diff(middle, axis=0), axis=1).sum() == pytest.approx(1.2, rel=0.03)
    assert middle[:, 1].min() < 1.75
    jelly = s3d.Sphere(0.2, segments=20).place_at((2, 0.5, 0)).add_to(scene)
    full = jelly.mass_properties().volume
    scene.simulate_soft(jelly, 1.0, pressure=1, stretch=0.6, at=0)
    for t in (0.4, 1.0):
        scene.evaluate(t)
        assert s3d.Mesh(jelly.geometry).mass_properties().volume == pytest.approx(full, rel=0.1)


def test_soft_body_follows_a_moving_pin(scene):
    pole = s3d.Box(0.1).add_to(scene)
    scene.play(pole.animate.move_to((1, 0, 0), 1))
    cape = s3d.Cloth((0.4, 0.4), upright=True, resolution=6).add_to(scene)
    scene.simulate_soft(cape, 1.2, pins=["top"], follow=pole, colliders=[], at=0)
    scene.evaluate(1.2)
    p = cape.geometry.positions
    assert p[p[:, 1] > 0.19][:, 0].mean() == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("make", [*[lambda k=k: ch.Animal(k) for k in ("mouse", "rabbit", "fox", "cat", "bear", "panda")], ch.Duck, ch.Elephant, ch.Human])
def test_every_character_stands_walks_and_acts(scene, floor, make):
    who = make().add_to(scene)
    scene.evaluate(0)
    assert who.bounds.min[1] == pytest.approx(0, abs=0.002)
    assert scene.inspect().ok, scene.inspect().summary()
    scene.play(who.walk_to((2, 0, 0), 2))
    scene.play(who.feel("joy", 0.5), at=0)
    scene.play(who.look_toward((5, 1, 5)), at=0)
    scene.play(who.wave(1), who.jump(0.3, 1), who.nod(), who.talk(1), who.turn_to((0, 0, 9)))
    low = []
    for t in np.linspace(0, 2, 9):
        scene.evaluate(t)
        low.append(who.bounds.min[1])
    assert max(low) < 0.4 * who.size_factor and min(low) > -0.05 * who.size_factor
    scene.evaluate(2)
    assert who.world_position == pytest.approx((2, 0, 0), abs=1e-9) and who._get("go") == 0
    assert who.forward == pytest.approx((1, 0, 0), abs=1e-6)
    scene.evaluate(3.5)
    assert who.bounds.min[1] > 0.1
    scene.evaluate(scene.duration)
    assert who.forward @ np.array([-2, 0, 9]) / np.hypot(2, 9) == pytest.approx(1, abs=1e-6)


def test_two_characters_and_wrong_moods(scene):
    a, b = ch.Animal("cat").add_to(scene), ch.Animal("cat").place_at((1, 0, 0)).add_to(scene)
    assert a.name != b.name
    for bad in (lambda: a.feel("hangry"), lambda: ch.Animal("dragon"), lambda: a.jump(-1)):
        with pytest.raises(s3d.InvalidParameterError):
            bad()


def test_human_reaches_and_holds(scene):
    h = ch.Human().add_to(scene)
    cup = s3d.Sphere(0.04).add_to(scene)
    h.hold(cup)
    goal = (-0.25, 1.15, 0.35)
    scene.play(h.reach_for(goal, 1))
    scene.evaluate(1)
    assert cup.world_position == pytest.approx(goal, abs=0.04)


def test_rain_stops_at_shelters(scene):
    roof = s3d.Box((2, 0.1, 2)).place_at((0, 2, 0)).add_to(scene)
    drops = fx.rain((1.5, 1.5), 60, shelters=[roof]).add_to(scene).children[0]
    for p in moved(scene, drops, np.linspace(0, 1, 7)):
        assert p[:, 1].min() > 2.0


@pytest.mark.parametrize("make", [fx.snow, fx.fountain, fx.sparks, fx.fire, fx.smoke, fx.confetti])
def test_effects_move_and_are_ignored_by_checks(scene, floor, make):
    e = make().add_to(scene)
    a, b = moved(scene, e, [1.0, 1.1])
    assert np.all(np.isfinite(a)) and not np.allclose(a, b)
    assert e not in scene.objects and a[:, 1].min() > -0.2


def test_boat_height_matches_the_water(scene):
    sea = fx.Water(6, 0.1, resolution=80).add_to(scene)
    scene.evaluate(1.7)
    p = sea.geometry.positions
    near = np.argmin(np.hypot(p[:, 0] - 0.3, p[:, 2] + 0.4))
    assert sea.height_at(p[near, 0], p[near, 2], 1.7) == pytest.approx(p[near, 1], abs=0.005)


def test_film_cuts_follows_and_zooms(scene):
    ball = s3d.Sphere(0.2).add_to(scene)
    scene.play(ball.animate.move_to((4, 0, 0), 2, ease="linear"))
    end = scene.film([s3d.Shot(1, (0, 1, 5), ball), s3d.Shot(1, (0, 1, 3), ball, follow=ball, to_fov=20)])
    assert end == 2 and scene.duration == 2
    cam = scene.camera
    for t in (0.5, 0.999, 1.0, 1.7):
        scene.evaluate(t)
        assert cam.forward @ (ball.center - cam.world_position) / np.linalg.norm(ball.center - cam.world_position) == pytest.approx(1)
    scene.evaluate(1.5)
    assert cam.world_position == pytest.approx((3, 1, 3)) and cam.fov == pytest.approx(30)
    with pytest.raises(s3d.AnimationConflictError):
        scene.film([s3d.Shot(1, (0, 0, 1), ball)])


def test_updaters_run_every_frame_and_export(scene, tmp_path):
    a, b = s3d.Box(0.2).add_to(scene), s3d.Box(0.2).add_to(scene)
    scene.play(a.animate.move_to((1, 0, 0), 1))
    b.add_updater(lambda n, t: setattr(n, "position", a.position + (0, 1, 0)))
    scene.evaluate(1)
    assert b.position == pytest.approx((1, 1, 0))
    assert scene.export_gltf(tmp_path / "a.glb").stat().st_size > 1000
