"""Regression test: ``delegation.worktree_isolation`` is registered in DEFAULT_CONFIG."""

import json
import os
from unittest.mock import patch

import pytest

from hermes_cli.config import _cmd_config_check, load_config, set_config_value
from hermes_cli.config_defaults import DEFAULT_CONFIG


@pytest.fixture()
def hermes_home(tmp_path):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").touch()
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
        yield home


def test_delegation_worktree_isolation_default_is_false():
    assert "worktree_isolation" in DEFAULT_CONFIG["delegation"]
    assert DEFAULT_CONFIG["delegation"]["worktree_isolation"] is False


def test_delegation_worktree_isolation_recognized_by_config_validation(hermes_home, capsys):
    (hermes_home / "config.yaml").write_text(
        json.dumps({"_config_version": DEFAULT_CONFIG["_config_version"], "delegation": {"worktree_isolation": True}}),
        encoding="utf-8",
    )

    _cmd_config_check(None)
    check_out = capsys.readouterr().out
    assert "unrecognized" not in check_out.lower()
    assert "not a recognized config key" not in check_out.lower()
    assert "worktree_isolation" not in check_out

    set_config_value("delegation.worktree_isolation", "false")
    set_out = capsys.readouterr()
    assert "Set delegation.worktree_isolation" in set_out.out
    assert "not a recognized config key" not in set_out.out
    assert "not a recognized config key" not in set_out.err
    assert load_config()["delegation"]["worktree_isolation"] is False
