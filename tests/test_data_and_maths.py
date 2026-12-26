"""Point clouds, flow pictures, graphs and formulas."""

import numpy as np
import pytest

import synapse3d as s3d
from synapse3d.core import math3d as m3


@pytest.fixture(scope="module")
def scan():
    shape = s3d.SDF.ellipsoid((0.5, 0.3, 0.2)).blend(s3d.SDF.sphere(0.15, (0.4, 0.3, 0)), softness=0.1).mesh(48)
    return shape, s3d.PointCloud.from_mesh(shape, 4000)


def test_normals_are_estimated_and_face_outward(scan):
    est = s3d.PointCloud(scan[1].points).estimate_normals()
    dot = np.einsum("ij,ij->i", est.normals, scan[1].normals)
    assert (dot > 0.9).mean() > 0.97


def test_alignment_recovers_a_large_unknown_motion(scan):
    m = m3.compose(np.array([0.6, 0.3, -0.5]), m3.quat_from_euler((140, 60, -100)), np.ones(3))
    other = s3d.PointCloud.from_mesh(scan[0], 2500, seed=9).transform(m)
    result = other.align_to(scan[1])
    assert result.overlap > 0.95
    assert result.matrix @ m == pytest.approx(np.eye(4), abs=0.01)


def test_reconstruction_gives_back_the_solid(scan):
    solid = s3d.PointCloud(scan[1].points).reconstruct(48)
    assert solid.geometry.watertight and solid.geometry.volume == pytest.approx(scan[0].geometry.volume, rel=0.04)


def test_cleaning_and_segmentation():
    rng = np.random.default_rng(0)
    floor = rng.uniform(-1, 1, (2000, 3)) * (1, 0.002, 1)
    a, b = rng.normal(size=(400, 3)) * 0.05 + (0.5, 0.4, 0), rng.normal(size=(300, 3)) * 0.05 + (-0.5, 0.4, 0)
    cloud = s3d.PointCloud(np.vstack([floor, a, b]))
    plane = cloud.find_plane(0.01)
    assert plane.normal == pytest.approx((0, 1, 0), abs=0.02) and plane.inliers.sum() == 2000
    labels = cloud.select(~plane.inliers).cluster(0.06)
    assert np.bincount(labels[labels >= 0])[:2] == pytest.approx([400, 300], abs=15)
    assert len(cloud.downsample(0.1)) < 900  # the floor fills 20 x 20 cells on both sides of y = 0
    far = s3d.PointCloud(np.vstack([a, [[5, 5, 5]]])).remove_outliers()
    assert far.points.max() < 2


def test_point_files_round_trip(scan, tmp_path):
    for name in ("a.xyz", "a.npy"):
        back = s3d.PointCloud.load(scan[1].save(tmp_path / name))
        assert back.points == pytest.approx(scan[1].points, abs=1e-6) and back.normals is not None
    with pytest.raises(s3d.SynapseError):
        s3d.PointCloud.load(tmp_path / "missing.xyz")


def test_depth_image_becomes_a_wall():
    p = s3d.PointCloud.from_depth(np.full((20, 30), 2.0), fov=90).points
    assert np.allclose(p[:, 2], -2) and np.ptp(p[:, 1]) == pytest.approx(4 * 19 / 20)


def test_streamlines_follow_circles():
    m = s3d.streamlines(lambda p: np.column_stack([-p[:, 2], 0 * p[:, 0], p[:, 0]]), [[0.5, 0, 0]], length=3, radius=0.01)
    r = np.hypot(m.geometry.positions[:, 0], m.geometry.positions[:, 2])
    assert r.min() > 0.485 and r.max() < 0.515
    with pytest.raises(s3d.InvalidParameterError):
        s3d.streamlines(lambda p: p[:, 0], [[0, 0, 0]])


def test_arrows_scatter_and_height_map():
    a = s3d.arrows([[0, 0, 0], [1, 0, 0]], [[0, 2, 0], [0, 1, 0]], size=0.5)
    assert a.size[1] == pytest.approx(0.5) and a.geometry.solid is not None
    assert s3d.scatter(np.zeros((1, 3)), 0.2).size == pytest.approx((0.4, 0.4, 0.4), abs=0.02)
    h = s3d.height_map([[0, 0, 1], [0, 0, 0]], (2, 1), 0.5)
    assert h.size == pytest.approx((2, 0.5, 1))
    top = h.geometry.positions[np.argmax(h.geometry.positions[:, 1])]
    assert top[0] == pytest.approx(1) and top[2] == pytest.approx(-0.5)


def test_axes_plot_and_markers():
    ax = s3d.Axes((0, 10), (0, 100), size=(2, 1, 1))
    assert ax.point(5, 50) == pytest.approx((0, 0, 0)) and ax.point(10, 100) == pytest.approx((1, 0.5, 0))
    curve = ax.plot(lambda x: x ** 2)
    assert curve.points[-1][:2] == pytest.approx((1, 0.5), abs=0.01)
    assert ax.marker(5, 25).position == pytest.approx((0, -0.25, 0))
    with pytest.raises(s3d.InvalidParameterError):
        ax.plot(lambda x: x + 1e6)
    with pytest.raises(s3d.InvalidParameterError):
        ax.surface(lambda x, z: x)
    assert s3d.Axes((-1, 1), (-1, 1), (-1, 1)).surface(lambda x, z: x * z).geometry.colors is not None


def test_formulas():
    for text in (r"E = mc^2", r"\frac{a+b}{\sqrt{c}} \le \sum_{i=0}^{n} x_i", r"\int_0^\infty e^{-x} dx", r"\partial \nabla \approx \ne \ge \to \prod"):
        assert s3d.Formula(text, 0.2).geometry.volume > 0
    tall, flat = s3d.Formula(r"\frac{1}{2}", 0.2), s3d.Formula("1", 0.2)
    assert tall.size[1] > 1.5 * flat.size[1]
    for bad in (r"\frac{1}{2", r"\banana", "}", "", "x^"):
        with pytest.raises(s3d.GeometryOperationError):
            s3d.Formula(bad)


def test_counter_and_bars(scene):
    c = s3d.Counter(0, prefix="$").add_to(scene)
    scene.play(c.count_to(1500, 2))
    assert c.text(1500) == "$1,500"
    start = scene.evaluate(0) and c.geometry
    assert scene.evaluate(2) and c.geometry is not start
    bars = s3d.bar_chart([1, 2, 4], ["a", "b", "c"], height=1).add_to(scene)
    assert scene.find("bar_3").size[1] == pytest.approx(1) and scene.find("bar_1").bounds.min[1] == pytest.approx(0, abs=1e-6)
    assert bars.ghost is False
    with pytest.raises(s3d.InvalidParameterError):
        s3d.bar_chart([-1, 2])
