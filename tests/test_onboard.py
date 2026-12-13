"""Adding Hearsay to a desktop app's mcpServers file keeps everything else in it."""

from __future__ import annotations

import json
from pathlib import Path

from hearsay import onboard


def test_adds_and_removes_without_touching_other_servers(tmp_path: Path):
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}, "theme": "dark"}))
    assert onboard.add_to_config(path)
    config = json.loads(path.read_text())
    assert config["mcpServers"]["hearsay"]["args"] == ["mcp"]
    assert config["mcpServers"]["other"] == {"command": "x"} and config["theme"] == "dark"
    onboard.remove_from_config(path)
    assert json.loads(path.read_text()) == {
        "mcpServers": {"other": {"command": "x"}},
        "theme": "dark",
    }


def test_never_overwrites_a_file_it_cannot_read(tmp_path: Path):
    path = tmp_path / "mcp.json"
    path.write_text("{ not json")
    assert not onboard.add_to_config(path)
    assert path.read_text() == "{ not json"


def test_skips_apps_that_are_not_installed(tmp_path: Path):
    assert not onboard.add_to_config(tmp_path / "missing" / "mcp.json")
