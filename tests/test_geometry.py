import numpy as np
import pytest
import trimesh

import synapse3d as s3d
from synapse3d import procedural as make

A = np.linspace(0, 2 * np.pi, 10, endpoint=False)
STAR = [(np.cos(a) * r, np.sin(a) * r) for a, r in zip(A, [0.5, 1] * 5, strict=True)]
SHAPES = {
    "box": lambda: s3d.Box((1, 2, 3)),
    "rounded": lambda: s3d.RoundedBox((1.6, 0.08, 0.9), 0.02),
    "sphere": lambda: s3d.Sphere(0.5),
    "cylinder": lambda: s3d.Cylinder(0.5, 2),
    "cone": lambda: s3d.Cone(0.5, 1),
    "capsule": lambda: s3d.Capsule(0.25, 1),
    "torus": lambda: s3d.Torus(0.5, 0.15),
    "text": lambda: s3d.Text3D("Hé B8!\nok"),
    "extrude": lambda: s3d.Extrude(STAR, 0.4),
    "extrude_bevel": lambda: s3d.Extrude(STAR, 0.4, bevel=0.05),
    "extrude_twist": lambda: s3d.Extrude(s3d.rectangle(2, 1), 1, holes=[s3d.circle(0.2)], twist=90),
    "revolve": lambda: s3d.Revolve([(0, 0), (1, 0), (0.5, 1), (0, 1)]),
    "revolve_part": lambda: s3d.Revolve([(1, 0), (2, 0), (2, 1), (1, 1)], angle=90),
    "loft": lambda: s3d.Loft([s3d.rectangle(1, 1), s3d.circle(0.3), STAR], height=2),
    "sweep": lambda: s3d.Sweep(s3d.circle(0.1), [(0, 0, 0), (1, 1, 0), (2, 0, 1), (3, 1, 1)]),
    "sweep_closed": lambda: s3d.Sweep(s3d.rectangle(0.1, 0.2), [(1, 0, 0), (0, 0.3, 1), (-1, 0, 0), (0, 0.3, -1)], closed=True),
    "surface": lambda: s3d.ParametricSurface(lambda u, v: (u, 0.1 * np.sin(6 * u), v)),
    "bevel": lambda: s3d.Box(1).bevel(0.1),
    "subdivide": lambda: s3d.Box(1).subdivide(3, smooth=True),
    "mirror": lambda: s3d.Extrude(np.array(STAR) + [0.8, 0], 0.2).mirror("x", merge=True),
    "linear": lambda: s3d.Box(0.5).linear_array(4, (1, 0, 0)),
    "radial": lambda: s3d.Box(0.2).radial_array(8, 1),
    "terrain": lambda: make.terrain(10, 1, 24),
    "gear": lambda: make.gear(),
    "stairs": lambda: make.stairs(),
    "mug": lambda: make.mug(),
}


@pytest.mark.parametrize("name", SHAPES)
def test_every_solid_is_watertight_with_valid_attributes(name):
    g = SHAPES[name]().geometry
    tm = trimesh.Trimesh(g.positions, g.faces, process=False)
    tm.merge_vertices(merge_norm=True, merge_tex=True)
    assert tm.is_watertight and tm.is_winding_consistent
    assert tm.volume == pytest.approx(g.volume, rel=1e-6) and g.volume > 0
    np.testing.assert_allclose(np.linalg.norm(g.normals, axis=1), 1, atol=1e-9)
    assert np.isfinite(g.uvs).all() and len(g.uvs) == len(g.positions)
    tri = g.positions[g.faces]
    outward = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (np.einsum("ij,ij->i", outward, g.normals[g.faces[:, 0]]) >= -1e-9).all()


def test_exact_sizes_and_volumes():
    np.testing.assert_allclose(s3d.Cylinder(0.3, 2).size, (0.6, 2, 0.6), atol=1e-9)
    np.testing.assert_allclose(s3d.RoundedBox((1, 2, 3), 0.1).size, (1, 2, 3), atol=1e-9)
    np.testing.assert_allclose(s3d.Capsule(0.25, 1).size, (0.5, 1, 0.5), atol=1e-9)
    assert s3d.Sphere(1, segments=256).geometry.volume == pytest.approx(4 / 3 * np.pi, rel=2e-3)
    assert s3d.Torus(1, 0.2, segments=256, tube_segments=128).geometry.volume == pytest.approx(2 * np.pi ** 2 * 0.04, rel=2e-3)


def test_booleans_have_exact_volume_and_respect_placement():
    a, b = s3d.Box(1), s3d.Box(1).translate(x=0.5)
    assert a.subtract(b).geometry.volume == pytest.approx(0.5)
    assert a.union(b).geometry.volume == pytest.approx(1.5)
    assert a.intersect(b).geometry.volume == pytest.approx(0.5)
    moved = s3d.Box(1, name="keep").translate(3, 1, 0).rotate(y=30)
    cut = moved.subtract(s3d.Box(0.5).place_at(moved.center))
    assert cut.name == "keep" and cut.geometry.volume == pytest.approx(0.875)
    np.testing.assert_allclose(cut.world_matrix, moved.world_matrix, atol=1e-12)


def test_extruded_plan_is_not_mirrored():
    ell = s3d.Extrude([(0, 0), (2, 0), (2, 1), (1, 1), (1, 3), (0, 3)], 1)
    np.testing.assert_allclose(ell.bounds.min, (0, -0.5, -3), atol=1e-9)
    np.testing.assert_allclose(ell.bounds.max, (2, 0.5, 0), atol=1e-9)


@pytest.mark.parametrize("make_it", [
    lambda: s3d.Box(0), lambda: s3d.Box((1, -1, 1)), lambda: s3d.Sphere(float("nan")), lambda: s3d.Cylinder(1, 0),
    lambda: s3d.RoundedBox(1, 0.6), lambda: s3d.Capsule(1, 1), lambda: s3d.Torus(0.1, 0.2), lambda: s3d.Text3D("  "),
    lambda: s3d.Text3D("\U0001f600"), lambda: s3d.Extrude([(0, 0), (1, 1)], 1), lambda: s3d.Extrude([(0, 0), (1, 1), (2, 2)], 1),
    lambda: s3d.Extrude(s3d.circle(0.1), 1, bevel=0.2), lambda: s3d.Revolve([(-1, 0), (1, 0), (0, 1)]),
    lambda: s3d.Loft([s3d.circle(1)]), lambda: s3d.Sweep(s3d.circle(0.1), [(0, 0, 0), (0, 0, 0)]),
    lambda: s3d.Box(1).subtract(s3d.Box(2)), lambda: s3d.Box(1).intersect(s3d.Box(1).translate(x=5)),
    lambda: s3d.Box(1).bevel(0.7), lambda: s3d.Plane(1).subtract(s3d.Box(0.1)), lambda: s3d.Box(1).union(),
    lambda: s3d.Box(1).union("cube"), lambda: s3d.Mesh.load("missing.glb"), lambda: s3d.Material(roughness=2),
    lambda: s3d.Material.metal("unobtainium"), lambda: s3d.Material.matte("not a colour"),
])
def test_invalid_input_never_escapes_as_a_raw_error(make_it):
    with pytest.raises(s3d.SynapseError) as e:
        make_it()
    assert e.value.suggestion


def test_load_round_trip(tmp_path):
    scene = s3d.Scene()
    s3d.Torus(0.5, 0.1).add_to(scene)
    for ext in ("stl", "obj", "ply"):
        path = scene.export_mesh(tmp_path / f"ring.{ext}")
        back = s3d.Mesh.load(path)
        assert back.geometry.watertight, ext
        assert back.geometry.volume == pytest.approx(s3d.Torus(0.5, 0.1).geometry.volume, rel=1e-4)
