"""Tests for G2 claims integration in `hermes ps` (`process_manager` + `subcommands/ps`)."""
from __future__ import annotations

import argparse
import json

from hermes_cli import coordination as co
from hermes_cli import process_manager as pm
from hermes_cli.subcommands.ps import _render_ps_text, build_ps_parsers, cmd_ps


def test_list_processes_no_db_creation_when_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert not (tmp_path / "coordination.db").exists()

    snap = pm.list_processes(hermes_home=tmp_path)

    assert snap["claims"] == []
    assert snap["summary"]["claims"] == 0
    assert not (tmp_path / "coordination.db").exists()


def test_list_processes_and_ps_json_include_claims(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    co.claim("path:/tmp/shared", "path", "sess-a")

    snap = pm.list_processes(hermes_home=tmp_path)
    assert snap["summary"]["claims"] == 1
    assert len(snap["claims"]) == 1
    assert snap["claims"][0]["resource_key"] == "path:/tmp/shared"
    assert snap["claims"][0]["owner_session"] == "sess-a"

    args = argparse.Namespace(json=True, tree=False, watch=False, orphans=False, claims=False)
    assert cmd_ps(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["summary"]["claims"] == 1
    assert out["claims"][0]["resource_key"] == "path:/tmp/shared"


def test_render_ps_text_and_claims_flag(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    co.claim("path:/tmp/shared", "path", "sess-a")

    snap = pm.list_processes(hermes_home=tmp_path)
    text = _render_ps_text(snap)
    assert "Active claims (1):" in text
    assert "path:/tmp/shared" in text
    assert "sess-a" in text

    # --claims flag parses cleanly and renders only claims section
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    build_ps_parsers(sub)
    parsed = parser.parse_args(["ps", "--claims"])
    assert parsed.claims is True

    assert cmd_ps(parsed) == 0
    claims_out = capsys.readouterr().out
    assert "Active claims (1):" in claims_out
    assert "Hermes processes" not in claims_out
