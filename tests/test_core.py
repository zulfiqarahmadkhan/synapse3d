import inspect
import json
import pkgutil

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import synapse3d as s3d
from synapse3d.core import math3d as m3


def test_quaternions_match_scipy():
    rng = np.random.default_rng(0)
    for e in rng.uniform(-180, 180, (200, 3)):
        q, ref = m3.quat_from_euler(e), Rotation.from_euler("XYZ", e, degrees=True)
        np.testing.assert_allclose(m3.quat_to_matrix(q), ref.as_matrix(), atol=1e-12)
        np.testing.assert_allclose(m3.quat_to_matrix(m3.quat_from_euler(m3.quat_to_euler(q))), ref.as_matrix(), atol=1e-7)
        np.testing.assert_allclose(m3.quat_to_matrix(m3.quat_from_matrix(ref.as_matrix())), ref.as_matrix(), atol=1e-12)


def test_world_matrix_through_three_levels():
    a = s3d.Group("a").translate(1, 0, 0).rotate(y=90)
    b = s3d.Group("b").translate(0, 0, 2).add_to(a)
    c = s3d.Box(1, name="c").translate(y=3).add_to(b)
    np.testing.assert_allclose(c.world_position, (3, 3, 0), atol=1e-12)


def test_reparent_keeps_world_transform():
    parent = s3d.Group("p").translate(1, 2, 3).rotate(20, 30, 40).scale_by(2)
    child = s3d.Box(1, name="c").translate(5, 0, 1).rotate(x=33)
    before = child.world_matrix
    child.reparent(parent)
    np.testing.assert_allclose(child.world_matrix, before, atol=1e-12)


def test_bounds_and_obb_of_rotated_box():
    b = s3d.Box((2, 1, 1)).rotate(y=45)
    np.testing.assert_allclose(b.bounds.size, (3 / np.sqrt(2), 1, 3 / np.sqrt(2)), atol=1e-9)
    np.testing.assert_allclose(b.obb.half_size, (1, 0.5, 0.5), atol=1e-9)


def test_semantic_sides_follow_the_object():
    chair = s3d.Box((1, 1, 2)).rotate(y=90)
    np.testing.assert_allclose(chair.front_center, (1, 0, 0), atol=1e-9)
    np.testing.assert_allclose(chair.top_center, (0, 0.5, 0), atol=1e-9)
    assert (chair.top_center + (0, 1, 0)).side == "top"


def test_attached_things_do_not_move_the_top():
    table = s3d.Box((1, 1, 1), name="table")
    s3d.Box(0.2, name="lamp").attach_to(table, "top_center", own_socket="bottom_center")
    assert table.top_center[1] == pytest.approx(0.5)
    assert table.bounds.max[1] == pytest.approx(0.7)


def test_cycles_and_duplicate_names_are_refused():
    a, b = s3d.Group("a"), s3d.Group("b")
    a.add(b)
    with pytest.raises(s3d.SceneGraphError):
        b.add(a)
    with pytest.raises(s3d.SceneGraphError):
        a.add(s3d.Group("b"))
    a.add(s3d.Box(1), s3d.Box(1))
    assert [c.name for c in a.children] == ["b", "box", "box_2"]


def test_clone_is_independent():
    a = s3d.Group("a").add(s3d.Box(1, name="x"))
    b = a.clone("b").translate(x=5)
    b.children[0].translate(y=1)
    np.testing.assert_allclose(a.children[0].world_position, 0)
    np.testing.assert_allclose(b.children[0].world_position, (5, 1, 0))


@pytest.mark.parametrize("bad", [(1, 2), "abc", (1, float("nan"), 0), None])
def test_bad_vectors_raise_structured_errors(bad):
    with pytest.raises(s3d.InvalidParameterError) as e:
        s3d.Box(1).place_at(bad)
    data = json.loads(json.dumps(e.value.to_dict()))
    assert data["code"] == "INVALID_PARAMETER" and data["suggestion"]


def test_socket_error_suggests_the_right_name():
    arm = s3d.Box(1, name="arm").add_socket("wrist_mount", (0, 1, 0))
    with pytest.raises(s3d.InvalidSocketError) as e:
        s3d.Box(1).attach_to(arm, "wrist_mont")
    assert "wrist_mount" in e.value.suggestion


def test_every_public_function_is_documented_and_typed():
    missing = []
    for info in pkgutil.walk_packages(s3d.__path__, "synapse3d."):
        module = __import__(info.name, fromlist=["x"])
        if not module.__doc__:
            missing.append(info.name)
        for name, obj in vars(module).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != info.name:
                continue
            members = [(name, obj)]
            if inspect.isclass(obj):
                members += [(f"{name}.{k}", getattr(v, "fget", None) or getattr(v, "__func__", v)) for k, v in vars(obj).items()
                            if not k.startswith("_") and (inspect.isfunction(v) or isinstance(v, (property, classmethod)))]
            for label, item in members:
                if (inspect.isfunction(item) or inspect.isclass(item)) and not inspect.getdoc(item):
                    missing.append(f"{info.name}.{label}: docstring")
                if inspect.isfunction(item) and item.__name__ != "<lambda>" and "return" not in item.__annotations__:
                    missing.append(f"{info.name}.{label}: return type")
    assert not missing
