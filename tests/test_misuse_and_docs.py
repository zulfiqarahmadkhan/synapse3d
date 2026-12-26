"""Plausible mistakes must give structured errors, and every documented snippet must run."""

import re
from pathlib import Path

import pytest

import synapse3d as s3d

ROOT = Path(__file__).parent.parent


@pytest.fixture
def box(scene, floor):
    return s3d.Box(1, name="crate").place_on(floor).add_to(scene)


@pytest.mark.parametrize("mistake", [
    lambda s, f, b: s3d.Box(1).place_on("floor"),
    lambda s, f, b: s3d.Box(1).place_on(f, offset=(1, 2, 3)),
    lambda s, f, b: s3d.Group("g").place_on(f),
    lambda s, f, b: s3d.Box(1).place_next_to("crate"),
    lambda s, f, b: s3d.Box(1).align_with("crate", "top"),
    lambda s, f, b: s3d.Box(1).attach_to("crate", "top_center"),
    lambda s, f, b: s3d.Box(1).add_to("scene"),
    lambda s, f, b: s.add("crate"),
    lambda s, f, b: s.find("create"),
    lambda s, f, b: s.play(b),
    lambda s, f, b: s.parallel(b),
    lambda s, f, b: s.play(b.animate.move_to("table")),
    lambda s, f, b: s.play(s3d.Box(1).animate.move_by((1, 0, 0))),
    lambda s, f, b: b.animate.move_to((0, 0, 0), ease="wobble"),
    lambda s, f, b: b.animate.move_to((0, 0, 0), duration=-1),
    lambda s, f, b: b.scale_by("big"),
    lambda s, f, b: b.scale_by(-1),
    lambda s, f, b: setattr(b, "material", 7),
    lambda s, f, b: setattr(b, "name", "floor"),
    lambda s, f, b: s.inspect("now"),
    lambda s, f, b: s.render_video("x.avi"),
    lambda s, f, b: s.set_environment("missing.hdr"),
    lambda s, f, b: s3d.Scene(resolution="big"),
    lambda s, f, b: s3d.Scene(background="#zz"),
])
def test_mistakes_give_structured_errors(scene, floor, box, mistake):
    with pytest.raises(s3d.SynapseError) as e:
        mistake(scene, floor, box)
    assert e.value.suggestion


def test_a_colour_works_as_a_material():
    assert s3d.Box(1, material="red").material.base_color == (1, 0, 0)


def test_a_single_action_works_where_a_list_is_expected(scene, box):
    assert scene.parallel(box.animate.move_by((1, 0, 0), 1)) == (0, 1)


def snippets():
    for name in ("README.md", "LLM_GUIDE.md"):
        for i, code in enumerate(re.findall(r"```python\n(.*?)```", (ROOT / name).read_text(encoding="utf8"), re.S)):
            yield pytest.param(code, id=f"{name}-{i + 1}", marks=[pytest.mark.gpu] if "render" in code else [])


@pytest.mark.parametrize("code", snippets())
def test_documented_code_runs(code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "snippet", "exec"), {"__name__": "snippet"})
