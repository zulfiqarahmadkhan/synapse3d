"""The pip package, the Claude plugin and the documentation must agree with each other."""

import json
import re
import tomllib
from pathlib import Path

import pytest

import synapse3d

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "plugin/skills/synapse3d"


def test_versions_agree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]
    plugin = json.loads((ROOT / "plugin/.claude-plugin/plugin.json").read_text(encoding="utf8"))
    assert synapse3d.__version__ == project["version"] == plugin["version"]


def test_plugin_carries_the_current_guide():
    guide = (ROOT / "LLM_GUIDE.md").read_text(encoding="utf8")
    assert (SKILL / "reference.md").read_text(encoding="utf8") == guide, "copy LLM_GUIDE.md to plugin/skills/synapse3d/reference.md"


@pytest.mark.gpu
def test_plugin_example_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for code in re.findall(r"```python\n(.*?)```", (SKILL / "SKILL.md").read_text(encoding="utf8"), re.S):
        exec(compile(code, "SKILL.md", "exec"), {"__name__": "snippet"})
    assert (tmp_path / "check.png").exists() and (tmp_path / "fox.mp4").exists()
