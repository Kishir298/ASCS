from __future__ import annotations

import pytest

from agent.config import load_config


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for name in (
        "AGENT_MODE",
        "AGENT_APPROVAL",
        "AGENT_PERMISSION_MODE",
        "AGENT_PERMISSION_RULES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AGENT_TUI_STATE_PATH", str(tmp_path / "tui_state.json"))


def test_default_permission_mode_is_full_access(tmp_path):
    config = load_config(workspace=str(tmp_path))
    assert config.permission_mode == "FULL_ACCESS"
    assert config.effective_permission_mode == "FULL_ACCESS"


def test_safe_maps_to_ask_and_cannot_be_weakened(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "SAFE")
    monkeypatch.setenv("AGENT_PERMISSION_MODE", "FULL_ACCESS")
    config = load_config(workspace=str(tmp_path))
    assert config.effective_permission_mode == "ASK"


def test_explicit_permission_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_PERMISSION_MODE", "allow_for_me")
    config = load_config(workspace=str(tmp_path))
    assert config.permission_mode == "ALLOW_FOR_ME"


def test_invalid_permission_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_config(workspace=str(tmp_path), permission_mode="YOLO")
