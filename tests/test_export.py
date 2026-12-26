import json
import struct

import numpy as np
import pytest
import trimesh

import synapse3d as s3d


def read_glb(path):
    data = path.read_bytes()
    magic, version, size = struct.unpack_from("<4sII", data)
    assert magic == b"glTF" and version == 2 and size == len(data)
    n = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + n])
    blob = data[28 + n:]

    def accessor(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        kind = np.float32 if a["componentType"] == 5126 else np.uint32
        return np.frombuffer(blob, kind, a["count"] * k, v["byteOffset"]).reshape(-1, k)
    return doc, accessor


@pytest.fixture
def animated(scene, floor):
    g = s3d.Group("cart").add_to(scene)
    s3d.Box(0.4, s3d.PBRMaterial.wood(), "crate").place_on(floor).add_to(g)
    s3d.Sphere(0.1, s3d.PBRMaterial.glass(), "dome").place_on(g.children[0]).add_to(g)
    scene.parallel([g.animate.move_by((1, 0, 0), 1), g.children[0].animate.rotate_by((0, 400, 0), 1)])
    return scene


def test_glb_loads_in_trimesh_with_the_same_geometry(animated, tmp_path):
    path = animated.export_gltf(tmp_path / "scene.glb")
    loaded = trimesh.load(path)
    lo, hi = loaded.bounds
    np.testing.assert_allclose(hi, np.max([o.bounds.max for o in animated.objects], axis=0), atol=1e-5)
    np.testing.assert_allclose(lo, np.min([o.bounds.min for o in animated.objects], axis=0), atol=1e-5)


def test_glb_animation_matches_the_timeline(animated, tmp_path):
    doc, accessor = read_glb(animated.export_gltf(tmp_path / "scene.glb"))
    anim = doc["animations"][0]
    paths = {(doc["nodes"][c["target"]["node"]]["name"], c["target"]["path"]): anim["samplers"][c["sampler"]] for c in anim["channels"]}
    assert set(paths) == {("cart", "translation"), ("crate", "rotation")}
    s = paths["cart", "translation"]
    for t, p in zip(accessor(s["input"])[:, 0], accessor(s["output"]), strict=True):
        np.testing.assert_allclose(animated.evaluate(float(t)).find("cart").position, p, atol=1e-6)
    q = accessor(paths["crate", "rotation"]["output"])
    assert (np.einsum("ij,ij->i", q[1:], q[:-1]) > 0).all()


def test_glb_structure(animated, tmp_path):
    doc, accessor = read_glb(animated.export_gltf(tmp_path / "scene.glb"))
    assert {m.get("alphaMode") for m in doc["materials"]} == {None, "BLEND"}
    assert "KHR_lights_punctual" in doc["extensionsUsed"] and doc["cameras"] and doc["images"]
    for v in doc["bufferViews"]:
        assert v["byteOffset"] % 4 == 0 and v["byteOffset"] + v["byteLength"] <= doc["buffers"][0]["byteLength"]
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            assert accessor(p["indices"]).max() < doc["accessors"][p["attributes"]["POSITION"]]["count"]


def test_export_errors(scene, tmp_path):
    with pytest.raises(s3d.ExportError):
        scene.export_gltf(tmp_path / "x.fbx")
    with pytest.raises(s3d.ExportError):
        scene.export_mesh(tmp_path / "x.stl")
