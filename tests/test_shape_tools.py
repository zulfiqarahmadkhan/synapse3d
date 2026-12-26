"""Mesh algorithms, blended shapes and volumes, checked against exact answers."""

import numpy as np
import pytest

import synapse3d as s3d
from synapse3d.geometry import meshops as ops
from synapse3d.geometry.bvh import build, ray_cast
from synapse3d.geometry.fields import march

BALL = 4 / 3 * np.pi * 0.125


@pytest.fixture(scope="module")
def ball():
    return s3d.SDF.sphere(0.5).mesh(48)


def test_sdf_sphere_is_a_closed_ball(ball):
    assert ball.geometry.watertight
    assert ball.geometry.volume == pytest.approx(BALL, rel=0.005)
    assert np.linalg.norm(ball.geometry.positions, axis=1) == pytest.approx(0.5, abs=0.002)


def test_both_surface_methods_enclose_the_same_volume():
    g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 31)] * 3, indexing="ij"), -1)
    v, f = march(np.linalg.norm(g, axis=-1) - 0.7, 0.0)
    assert (ops.edges(f)[2] == 2).all()
    assert ops.mass_properties(v / 15, f).volume == pytest.approx(4 / 3 * np.pi * 0.343, rel=0.01)


def test_sdf_operations():
    a, b = s3d.SDF.sphere(0.5), s3d.SDF.box((1, 1, 1), (0.5, 0, 0))
    half = (a - b).mesh(48).geometry.volume
    assert half == pytest.approx(BALL / 2, rel=0.03)
    assert (a & b).mesh(48).geometry.volume == pytest.approx(BALL / 2, rel=0.03)
    two = s3d.SDF.sphere(0.3, (-0.28, 0, 0)), s3d.SDF.sphere(0.3, (0.28, 0, 0))
    assert two[0].blend(two[1], softness=0.2).mesh(48).geometry.volume > (two[0] | two[1]).mesh(48).geometry.volume * 1.01
    assert s3d.SDF.box((0.2, 0.2, 0.2)).repeat((3, 1, 1), (0.5, 0, 0)).mesh(60).split_parts().__len__() == 3


def test_volume_from_mesh_measures_distance():
    volume = s3d.Volume.from_mesh(s3d.Sphere(0.5), 40)
    p = np.random.default_rng(1).uniform(-0.5, 0.5, (300, 3))
    assert volume.sample(p) == pytest.approx(np.linalg.norm(p, axis=1) - 0.5, abs=0.01)


def test_isosurface_side_and_empty_level():
    volume = s3d.Volume.from_function(lambda p: np.exp(-(p ** 2).sum(axis=1) * 4), resolution=32)
    assert volume.isosurface(0.5, inside="above").geometry.volume == pytest.approx(4 / 3 * np.pi * (np.log(2) / 4) ** 1.5, rel=0.03)
    with pytest.raises(s3d.GeometryOperationError):
        volume.isosurface(5)


@pytest.mark.parametrize("change", [lambda m: m.twist(180), lambda m: m.bend(90), lambda m: m.smooth(), lambda m: m.repair()])
def test_reshaping_keeps_the_volume(change):
    out = change(s3d.Box((0.3, 1, 0.3)).subdivide(4))
    assert out.geometry.watertight
    assert out.geometry.volume == pytest.approx(0.09, rel=0.05)


def test_bend_makes_an_arc():
    out = s3d.Box((0.1, 1, 0.1)).bend(180)
    assert out.size[0] == pytest.approx(2 / np.pi + 0.1, rel=0.03)


def test_simplify_stays_close(ball):
    small = ball.simplify(600)
    assert len(small.geometry.faces) <= 600 and small.geometry.watertight
    assert small.geometry.volume == pytest.approx(BALL, rel=0.02)
    v = small.geometry.welded[0]
    assert np.linalg.norm(v, axis=1) == pytest.approx(0.5, abs=0.01)


def test_simplify_keeps_open_borders():
    sheet = s3d.Cloth((1, 1), resolution=20).simplify(40)
    assert sheet.size == pytest.approx((1, 0, 1), abs=1e-6)


def test_repair_closes_a_broken_mesh(ball):
    v, f = ball.geometry.welded
    f = f[4:].copy()
    f[::3] = f[::3][:, ::-1]
    broken = s3d.Mesh(s3d.Geometry.from_arrays(v, f))
    assert not broken.geometry.watertight
    fixed = broken.repair()
    assert fixed.geometry.watertight and fixed.mass_properties().volume == pytest.approx(BALL, rel=0.01)


def test_mass_properties_of_a_box():
    m = s3d.Box((1, 2, 3)).mass_properties()
    assert (m.volume, m.area) == pytest.approx((6, 22))
    assert np.diag(m.inertia) == pytest.approx(6 / 12 * np.array([4 + 9, 1 + 9, 1 + 4]))
    assert m.center == pytest.approx((0, 0, 0), abs=1e-9)


def test_curvature_of_a_sphere():
    v, f = s3d.Sphere(0.5, segments=96).geometry.welded
    mean, gauss = ops.curvature(v, f)
    assert np.median(mean) == pytest.approx(2, rel=0.03) and np.median(gauss) == pytest.approx(4, rel=0.05)


def test_section_and_contours():
    outline = s3d.Sphere(0.5, segments=96).translate(y=1).section("y", 1.3)
    assert len(outline) == 1 and np.allclose(outline[0][0], outline[0][-1])
    assert np.hypot(outline[0][:, 0], outline[0][:, 2]) == pytest.approx(0.4, abs=0.003)


def test_ray_cast_matches_testing_every_triangle():
    rng = np.random.default_rng(0)
    tri = rng.uniform(-1, 1, (300, 1, 3)) + rng.uniform(-0.2, 0.2, (300, 3, 3))
    o, d = rng.uniform(-2, 2, (200, 3)), rng.normal(size=(200, 3))
    fast, _ = ray_cast(tri, o, d)
    slow = np.min([ray_cast(t[None], o, d)[0] for t in tri], axis=0)
    assert np.allclose(fast, slow) and np.isfinite(fast).any()
    assert sorted(build(tri).order) == list(range(300))
    hit = s3d.Box(1).translate(y=2).ray_cast((0, 5, 0), (0, -2, 0))
    assert hit.distance == pytest.approx(2.5) and hit.normal == pytest.approx((0, 1, 0))
    assert s3d.Box(1).ray_cast((0, 5, 0), (0, 1, 0)) is None


def test_color_by_paints_low_to_high():
    box = s3d.Box(1).color_by("y", ["black", "white"])
    g = box.geometry
    assert g.colors[g.positions[:, 1] > 0].min() == 1 and g.colors[g.positions[:, 1] < 0].max() == 0
    with pytest.raises(s3d.InvalidParameterError):
        s3d.Box(1).color_by([1, 2, 3])
    with pytest.raises(s3d.InvalidParameterError):
        s3d.Box(1).color_by("y", "nope")


def test_reshape_functions_are_checked():
    for bad in (lambda p: p[:2], lambda p: None, lambda p: p * np.nan):
        with pytest.raises(s3d.GeometryOperationError):
            s3d.Box(1).reshape(bad)


def test_loop_subdivision_rounds_a_cube():
    out = s3d.Box(1).subdivision_surface(3)
    assert out.geometry.watertight and 0.2 < out.geometry.volume < 0.6
