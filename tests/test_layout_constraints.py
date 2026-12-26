import json

import numpy as np
import pytest

import synapse3d as s3d
from synapse3d import procedural as make
from synapse3d.layout.collision import parts_of, separation


def depth(a, b):
    r = separation(parts_of(a), parts_of(b))
    return None if r is None else r[0]


def test_place_on_is_flush_and_stacks(scene, floor):
    boxes = [s3d.Box(0.5, name=f"b{i}") for i in range(4)]
    under = floor
    for b in boxes:
        under = b.place_on(under).add_to(scene)
    for i, b in enumerate(boxes):
        assert b.bounds.min[1] == pytest.approx(0.5 * i, abs=2e-6)
    r = scene.inspect()
    assert not r.collisions and all(s.is_grounded for s in r.support)
    assert r.support[2].supported_by == ["b0"]


def test_settle_uses_the_real_surface():
    bowl = s3d.Sphere(1).subtract(s3d.Sphere(0.9), s3d.Box(2).translate(y=1))
    ball = s3d.Sphere(0.2).place_on(bowl)
    assert ball.bounds.min[1] == pytest.approx(-0.9, abs=5e-3)
    top = s3d.Sphere(0.2).place_on(bowl, settle=False)
    assert top.bounds.min[1] == pytest.approx(bowl.bounds.max[1], abs=1e-9)


def test_plank_across_two_supports():
    """No vertex of either object is above or below the other, which defeats vertex ray casting."""
    legs = s3d.Group("trestles").add(s3d.Box((0.1, 1, 3), name="l").translate(x=-1), s3d.Box((0.1, 1, 3), name="r").translate(x=1))
    plank = s3d.Box((4, 0.05, 0.3)).place_on(legs)
    assert plank.bounds.min[1] == pytest.approx(0.5, abs=2e-6)


def test_place_on_rotated_object_and_align(floor):
    tilted = s3d.Box(1).rotate(z=45).place_on(floor)
    assert tilted.bounds.min[1] == pytest.approx(0, abs=2e-6)
    corner = s3d.Box(1).place_on(floor, align="front_right")
    np.testing.assert_allclose(corner.bounds.max[[0, 2]], (5, 5), atol=1e-9)


def test_missing_the_target_is_explained(floor):
    with pytest.raises(s3d.PlacementError) as e:
        s3d.Box(1).place_on(floor, offset=(20, 0))
    assert "offset" in e.value.suggestion


@pytest.mark.parametrize("side,axis,sign", [("left", 0, -1), ("right", 0, 1), ("front", 2, 1), ("back", 2, -1), ("top", 1, 1)])
def test_place_next_to_has_exact_gap(side, axis, sign):
    a, b = s3d.Box((1, 2, 1)), s3d.Cylinder(0.3, 1)
    b.place_next_to(a, side, gap=0.05)
    gap = b.bounds.min[axis] - a.bounds.max[axis] if sign > 0 else a.bounds.min[axis] - b.bounds.max[axis]
    assert gap == pytest.approx(0.05, abs=1e-9)


def test_place_next_to_follows_the_target_axes():
    a = s3d.Box((2, 1, 1)).rotate(y=90)
    b = s3d.Box(0.5).place_next_to(a, "right", gap=0.1)
    assert b.center[2] == pytest.approx(-(1 + 0.1 + 0.25))


def test_facing_and_look_at():
    a = s3d.Box(1).place_at((0, 0, 0)).facing((3, 5, 0))
    np.testing.assert_allclose(a.forward, (1, 0, 0), atol=1e-12)
    np.testing.assert_allclose(a.local_axes[:, 1], (0, 1, 0), atol=1e-12)
    cam = s3d.Camera().place_at((1, 2, 3)).look_at((0, 0, 0))
    np.testing.assert_allclose(cam.forward, -np.array([1, 2, 3]) / np.sqrt(14), atol=1e-12)
    s3d.Camera().place_at((0, 5, 0)).look_at((0, 0, 0))  # straight down must not fail
    with pytest.raises(s3d.PlacementError):
        s3d.Box(1).facing((0, 5, 0))


def test_attach_follows_parent(scene):
    arm = s3d.Box((0.1, 1, 0.1), name="arm").add_socket("hand", (0, 0.5, 0), rotation=(0, 0, 90)).add_to(scene)
    tool = s3d.Box(0.2, name="tool").attach_to(arm, "hand", own_socket="bottom_center")
    np.testing.assert_allclose(tool.world_position, (-0.1, 0.5, 0), atol=1e-12)
    arm.translate(x=2).rotate(z=-90)
    np.testing.assert_allclose(tool.world_position, (2.5, 0.1, 0), atol=1e-9)


def test_distribute_and_align():
    boxes = [s3d.Box(w).translate(x=x) for w, x in ((1, 0), (2, 1), (1, 10))]
    s3d.distribute(boxes)
    gaps = [b.bounds.min[0] - a.bounds.max[0] for a, b in zip(boxes, boxes[1:], strict=False)]
    assert gaps[0] == pytest.approx(gaps[1]) and gaps[0] == pytest.approx(3.5)
    boxes[0].align_with(boxes[1], "top", "center_z")
    assert boxes[0].bounds.max[1] == pytest.approx(1)


def test_penetration_matches_closed_form():
    assert depth(s3d.Box(1), s3d.Box(1).translate(x=0.9)) == pytest.approx(0.1, abs=1e-9)
    assert depth(s3d.Box(1), s3d.Box(1).translate(x=1.0)) is None
    for n, facet_error in ((32, 0.012), (64, 0.004)):  # inscribed facets make the solids slightly smaller
        a, b = s3d.Sphere(0.5, segments=n), s3d.Sphere(0.5, segments=n).translate(0.3, 0.4, 0.5)
        assert depth(a, b) == pytest.approx(1 - np.sqrt(0.5), abs=facet_error)
    # a 45 degree edge pushed 0.1 into a face
    assert depth(s3d.Box(1).rotate(z=45).translate(y=np.sqrt(0.5) + 0.4), s3d.Box(1)) == pytest.approx(0.1, abs=1e-6)


def test_reported_shift_really_separates_random_pairs():
    rng = np.random.default_rng(1)
    kinds = [lambda: s3d.Box((0.4, 0.9, 0.6)), lambda: s3d.Cylinder(0.3, 0.8, segments=24), lambda: s3d.Torus(0.4, 0.12, segments=24, tube_segments=12),
             lambda: s3d.Cone(0.4, 0.8, segments=24)]
    hits = 0
    for _ in range(40):
        a, b = (kinds[rng.integers(4)]().rotate(*rng.uniform(0, 360, 3)).translate(*rng.uniform(-0.35, 0.35, 3)) for _ in range(2))
        r = separation(parts_of(a), parts_of(b))
        if r is None:
            continue
        hits += 1
        a._move_world(r[1] * (r[0] + 1e-4))
        assert depth(a, b) is None or depth(a, b) < 2e-4
    assert hits > 20


def test_concave_objects_can_contain_others(scene, floor):
    mug = make.mug(0.05, 0.1).place_on(floor).add_to(scene)
    s3d.Cylinder(0.01, 0.12, name="pen").place_on(mug).add_to(scene)
    r = scene.inspect()
    assert not r.collisions
    pen = next(s for s in r.support if s.name == "pen")
    assert pen.is_grounded and pen.supported_by == ["mug"]


def test_collision_report_is_actionable(scene, floor):
    laptop = s3d.Box((0.3, 0.02, 0.2), name="laptop").place_on(floor).add_to(scene)
    mug = s3d.Cylinder(0.04, 0.1, name="mug").place_on(floor, offset=(0.158, 0)).add_to(scene)
    r = scene.inspect()
    c = r.collisions[0]
    assert set(c.pair) == {"mug", "laptop"} and c.severity == "ERROR"
    first = {"mug": mug, "laptop": laptop}[c.pair[0]]
    first._move_world(np.array(c.move_first_by) * 1.001)
    assert not scene.inspect().collisions
    json.loads(r.to_json())


def test_resolve_collisions_keeps_objects_on_the_floor(scene, floor):
    rng = np.random.default_rng(3)
    for i in range(8):
        s3d.Box(0.4, name=f"b{i}").place_on(floor, offset=rng.uniform(-0.4, 0.4, 2)).add_to(scene)
    with pytest.raises(s3d.SpatialCollisionError):
        scene.resolve_collisions(mode="raise")
    assert scene.resolve_collisions() > 0
    r = scene.inspect()
    assert not r.collisions and all(s.is_grounded for s in r.support)


def test_floating_sunken_unstable(scene, floor):
    s3d.Box(1, name="floats").place_at((0, 1.0, 0)).add_to(scene)
    s3d.Box(1, name="sunk").place_at((2, 0.3, 0)).add_to(scene)
    shelf = s3d.Box((1, 1, 1), name="shelf").place_on(floor, offset=(-3, 0)).add_to(scene)
    s3d.Box((1, 0.1, 0.1), name="tips").place_on(shelf, offset=(0.8, 0)).add_to(scene)
    rider = s3d.Box(0.1, name="rider").place_at((0, 1.55, 0)).add_to(scene)
    r = scene.inspect()
    codes = {(i.code, i.nodes[0]) for i in r.issues}
    assert {("FLOATING", "floats"), ("COLLISION", "sunk"), ("UNSTABLE", "tips"), ("FLOATING_SUPPORT", "rider")} <= codes
    assert next(s for s in r.support if s.name == "floats").distance_to_floor == pytest.approx(0.5, abs=1e-5)
    assert next(c for c in r.collisions if "sunk" in c.pair).overlap_m == pytest.approx(0.2, abs=1e-6)
    rider.set_floating()
    assert ("FLOATING_SUPPORT", "rider") not in {(i.code, i.nodes[0]) for i in scene.inspect().issues}


def test_box_flush_against_a_wall_is_still_floating(scene, floor):
    s3d.Box((1, 3, 1), name="wall").place_on(floor).set_fixed().add_to(scene)
    s3d.Box(0.5, name="box").place_at((0.75, 1.0, 0)).add_to(scene)
    s = next(s for s in scene.inspect().support if s.name == "box")
    assert not s.is_grounded and s.distance_to_floor == pytest.approx(0.75, abs=1e-4)


def test_camera_framing(scene, floor):
    ball = s3d.Sphere(0.3, name="ball").place_on(floor).add_to(scene)
    scene.camera.place_at((0, 1, 4)).look_at(ball)
    assert scene.inspect().framing[0].status == "visible"
    scene.camera.look_at((0, 1, 9))
    assert scene.inspect().framing[0].status == "out_of_view"
    scene.camera.look_at((2.6, 1, 0))
    assert scene.inspect().framing[0].status == "clipped"
    scene.camera.look_at(ball)
    s3d.Box((2, 2, 0.1), name="screen").place_on(floor, offset=(0, 2)).add_to(scene)
    assert next(f for f in scene.inspect().framing if f.name == "ball").status == "occluded"


def test_camera_frame_fits_objects(scene, floor):
    a = s3d.Box((3, 0.2, 0.2), name="a").place_on(floor).add_to(scene)
    b = s3d.Box((0.2, 2, 0.2), name="b").place_on(floor, offset=(0, 1)).add_to(scene)
    scene.camera.place_at((4, 3, 5)).look_at((0, 0.5, 0)).frame(a, b)
    assert {f.status for f in scene.inspect(subjects=[a, b]).framing} == {"visible"}


@pytest.mark.parametrize("build", [make.table, make.chair, make.bookshelf, make.lamp, make.mug, make.stairs, make.gear])
def test_furniture_stands_on_the_floor(scene, floor, build):
    build(name="item").place_on(floor).add_to(scene)
    r = scene.inspect()
    assert r.ok and r.support[1].is_grounded and r.support[1].is_stable


def test_objects_on_terrain(scene):
    land = make.terrain(10, 1, 32, seed=2).add_to(scene)
    for i in range(4):
        s3d.Sphere(0.2, name=f"s{i}").place_on(land, offset=(i - 2, 1)).add_to(scene)
    r = scene.inspect()
    assert not r.collisions and all(s.is_grounded for s in r.support)
