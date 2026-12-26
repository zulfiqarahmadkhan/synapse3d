import numpy as np
import pytest

import synapse3d as s3d
from synapse3d.animation.easing import resolve_ease, spring_curve


def snapshot(scene):
    return b"".join(n.world_matrix.tobytes() + np.float64(n.opacity).tobytes() for n in scene.nodes)


@pytest.fixture
def busy(scene, floor):
    """A scene that uses every kind of action."""
    box = s3d.Box(0.3, name="box").place_on(floor).add_to(scene)
    ball = s3d.Sphere(0.2, name="ball").place_on(floor, offset=(2, 0)).add_to(scene)
    limb = s3d.Limb((0.5, 0.4), name="arm").place_at((0, 0, -2)).add_to(scene)
    long = s3d.Limb((0.3, 0.3, 0.3, 0.2), name="tentacle").place_at((-2, 0, -2)).add_to(scene)
    a = box.animate
    scene.play(a.move_to((1, 1, 1), 1, "back_out"), a.move_by((0, 1, 0), 0.5), a.spring_to((0, 0.15, 0)),
               a.follow_path([(1, 0, 0), (2, 1, 1)], 1))
    scene.parallel([a.rotate_by((0, 720, 0), 1), a.scale_to(2, 1), a.fade_to(0.3, 1),
                    ball.animate.keyframes({0: (2, 0.2, 0), 1: (2, 1, 0), 2: (0, 0.2, 0)})], at=0)
    scene.parallel([limb.reach_for((0.3, 0.6, -1.7), 1), long.reach_for((-1.6, 0.5, -1.8), 1),
                    scene.camera.animate.look_at(box, 1), scene.camera.animate.move_by((1, 0, 0), 3)], at=0.5)
    return scene


def test_scrubbing_is_bit_identical_in_any_order(busy):
    times = np.linspace(0, busy.duration + 1, 40)
    forward = {t: snapshot(busy.evaluate(t)) for t in times}
    for t in np.random.default_rng(0).permutation(times):
        assert snapshot(busy.evaluate(t)) == forward[t]
    assert snapshot(busy.evaluate(1.5)) == snapshot(busy.evaluate(0.5).evaluate(1.5))


def test_motion_is_continuous(busy):
    h = 1e-4
    for t in np.arange(0, busy.duration, 0.05):
        a = [n.world_matrix for n in busy.evaluate(t).nodes]
        b = [n.world_matrix for n in busy.evaluate(t + h).nodes]
        assert max(np.abs(x - y).max() for x, y in zip(a, b, strict=True)) < 0.01, t


def test_move_to_anchor_rests_on_the_surface(scene, floor):
    table = s3d.Box((1, 0.7, 1), name="table").place_on(floor).add_to(scene)
    mug = s3d.Cylinder(0.04, 0.1, name="mug").place_on(floor, offset=(2, 0)).add_to(scene)
    scene.play(mug.animate.move_to(table.top_center, 1, arc=0.3))
    scene.evaluate(1)
    assert mug.bounds.min[1] == pytest.approx(0.7, abs=1e-5)
    assert scene.inspect_timeline().ok


def test_actions_chain_from_where_the_last_one_ended(scene):
    b = s3d.Box(1, name="b").add_to(scene)
    span = scene.play(b.animate.move_by((1, 0, 0), 1).then(b.animate.move_by((0, 1, 0), 1)))
    assert span == (0, 2) and scene.duration == 2
    np.testing.assert_allclose(scene.evaluate(2).find("b").world_position, (1, 1, 0))
    np.testing.assert_allclose(scene.evaluate(0).find("b").world_position, 0)


def test_stagger_and_wait(scene):
    boxes = [s3d.Box(0.1, name=f"b{i}").translate(x=i).add_to(scene) for i in range(3)]
    scene.wait(1)
    span = scene.stagger(boxes, lambda b: b.animate.move_by((0, 1, 0), 0.5), delay=0.2)
    assert span == pytest.approx((1, 1.9))


def test_rotate_by_full_turns(scene):
    b = s3d.Box(1, name="b").add_to(scene)
    scene.play(b.animate.rotate_by((0, 720, 0), 1, "linear"))
    np.testing.assert_allclose(scene.evaluate(0.125).find("b").local_axes[:, 2], (1, 0, 0), atol=1e-9)
    np.testing.assert_allclose(scene.evaluate(1).find("b").local_axes, np.eye(3), atol=1e-9)


def test_orbit_keeps_radius_and_aim(scene):
    cam = scene.camera.place_at((3, 2, 0)).look_at((0, 0.5, 0))
    scene.play(cam.animate.orbit((0, 0.5, 0), angle=90, duration=2))
    for t in np.linspace(0, 2, 9):
        scene.evaluate(t)
        to = np.array([0, 0.5, 0]) - cam.world_position
        assert np.linalg.norm(to) == pytest.approx(np.sqrt(11.25))
        np.testing.assert_allclose(cam.forward, to / np.linalg.norm(to), atol=1e-9)
    np.testing.assert_allclose(cam.world_position, (0, 2, -3), atol=1e-9)


def test_look_at_tracks_a_moving_node(scene):
    ball = s3d.Sphere(0.1, name="ball").add_to(scene)
    scene.parallel([ball.animate.move_to((2, 1, 0), 2), scene.camera.animate.look_at(ball, 0.5)])
    scene.evaluate(1.3)
    to = np.asarray(ball.center) - scene.camera.world_position
    np.testing.assert_allclose(scene.camera.forward, to / np.linalg.norm(to), atol=1e-9)


def test_animation_inside_a_transformed_parent(scene):
    g = s3d.Group("g").translate(1, 0, 0).rotate(y=90).scale_by(2).add(s3d.Box(1, name="b")).add_to(scene)
    scene.play(g.children[0].animate.move_to((5, 1, 2), 1))
    np.testing.assert_allclose(scene.evaluate(1).find("b").world_position, (5, 1, 2), atol=1e-9)


def test_conflicts_are_refused_and_leave_the_timeline_unchanged(scene):
    b = s3d.Box(1, name="b").add_to(scene)
    scene.play(b.animate.move_to((1, 0, 0), 2))
    before = len(scene.timeline.clips)
    with pytest.raises(s3d.AnimationConflictError) as e:
        scene.parallel([b.animate.rotate_by((0, 9, 0), 1), b.animate.move_to((0, 1, 0), 1)], at=1)
    assert "2 s" in e.value.suggestion
    assert len(scene.timeline.clips) == before
    b.rotation = (0, 45, 0)  # the failed action must not have locked this channel
    with pytest.raises(s3d.AnimationConflictError):
        b.position = (0, 0, 0)


def test_forgotten_actions_are_reported(scene, floor):
    b = s3d.Box(1, name="b").place_on(floor).add_to(scene)
    b.animate.move_to((1, 0.5, 0))
    assert "UNSCHEDULED_ACTION" in {i.code for i in scene.inspect().issues}


def test_collision_during_motion_is_found(scene, floor):
    s3d.Box((0.2, 1, 2), name="wall").place_on(floor).add_to(scene)
    b = s3d.Box(0.3, name="b").place_on(floor, offset=(-1.5, 0)).add_to(scene)
    scene.play(b.animate.move_by((3, 0, 0), 2, "linear"))
    assert scene.inspect(0).ok and scene.inspect(2).ok
    bad = scene.inspect_timeline(9)
    assert {i.code for i in bad.errors} == {"COLLISION"} and 0.7 < bad.errors[0].time < 1.3


@pytest.mark.parametrize("name", [n for n in vars(s3d.Ease) if n.isupper()])
def test_easings_hit_both_ends(name):
    raw, f = getattr(s3d.Ease, name), resolve_ease(name.lower())
    assert raw(0.0) == pytest.approx(0, abs=1e-3) and raw(1.0) == pytest.approx(1, abs=1e-3)
    assert f(0) == 0 and f(1) == 1


@pytest.mark.parametrize("damping", [4, 2 * np.sqrt(120), 60])
def test_spring_matches_numeric_integration(damping):
    x, settle = spring_curve(120, damping)
    pos, vel, dt = 0.0, 0.0, 1e-5
    for i in range(1, 50001):
        vel += (120 * (1 - pos) - damping * vel) * dt
        pos += vel * dt
        if i % 10000 == 0:
            assert x(i * dt) == pytest.approx(pos, abs=1e-3)
    assert abs(x(settle) - 1) < 2e-3


@pytest.mark.parametrize("lengths", [(0.5, 0.45), (0.3, 0.3, 0.25), (0.2,) * 6])
def test_ik_reaches_targets_without_stretching(scene, lengths):
    rng = np.random.default_rng(5)
    base = s3d.Group("base").place_at((1, 0.5, 0)).rotate(10, 20, 30).add_to(scene)
    limb = s3d.Limb(lengths, name="limb").add_to(base)
    for _ in range(10):
        d = rng.normal(size=3)
        goal = limb.world_position + d / np.linalg.norm(d) * rng.uniform(0.3, 0.97) * sum(lengths)
        limb.pose(goal)
        np.testing.assert_allclose(limb.tip.world_position, goal, atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(np.diff(limb._points(), axis=0), axis=1), lengths, atol=1e-9)


def test_animated_reach_and_unreachable_target(scene):
    limb = s3d.Limb((0.5, 0.45), name="limb").add_to(scene)
    scene.play(limb.reach_for((0.4, 0.4, 0.2), 1), limb.reach_for((-0.4, 0.3, 0.2), 1))
    np.testing.assert_allclose(scene.evaluate(1).find("tip").world_position, (0.4, 0.4, 0.2), atol=1e-6)
    np.testing.assert_allclose(scene.evaluate(2).find("tip").world_position, (-0.4, 0.3, 0.2), atol=1e-6)
    with pytest.raises(s3d.IKTargetUnreachableError) as e:
        scene.play(limb.reach_for((3, 0, 0), 1))
    assert e.value.details["max_reach"] == pytest.approx(0.95)


def test_physics_bakes_to_a_scrubbable_timeline(scene, floor):
    pytest.importorskip("mujoco")
    b = s3d.Box(0.3, name="b").place_at((0, 1.0, 0)).rotate(20, 0, 10).add_to(scene)
    r = scene.simulate(2.0)
    assert r.settled and r.end == 2
    scene.evaluate(0.2)
    assert b.world_position[1] == pytest.approx(1 - 0.5 * 9.81 * 0.04, abs=0.02)
    scene.evaluate(2)
    assert b.bounds.min[1] == pytest.approx(0, abs=1e-3)
    assert scene.inspect(2).ok
    a = snapshot(scene.evaluate(1.234))
    assert snapshot(scene.evaluate(0.1).evaluate(1.234)) == a
