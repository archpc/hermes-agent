"""Tests for /save — the conversation snapshot slash command.

Regression: the old implementation wrote ``hermes_conversation_<ts>.json``
to the current working directory (CWD). Users who ran /save expected the
file to be discoverable via ``hermes sessions browse``, but CWD-resident
snapshots are not indexed in the state DB and are generally invisible.
The fix writes snapshots under ``~/.hermes/sessions/saved/`` and prints
the absolute path plus the resume hint for the live session.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Clear any cached hermes_home computation
    import hermes_constants
    if hasattr(hermes_constants, "_hermes_home_cache"):
        hermes_constants._hermes_home_cache = None
    return home


def _make_stub_cli(history):
    """Build a minimal object exposing just what save_conversation uses."""
    return SimpleNamespace(
        conversation_history=history,
        model="test-model",
        session_id="20260101_120000_abc123",
        session_start=datetime(2026, 1, 1, 12, 0, 0),
    )


def test_save_conversation_writes_under_hermes_home(hermes_home, tmp_path, monkeypatch, capsys):
    """Snapshot must land under ~/.hermes/sessions/saved/, not CWD."""
    # Change CWD to a different directory to prove the file does NOT go there.
    work = tmp_path / "somewhere-else"
    work.mkdir()
    monkeypatch.chdir(work)

    # Import fresh to pick up the HERMES_HOME fixture
    for mod in [m for m in sys.modules if m.startswith("cli") or m == "hermes_constants"]:
        sys.modules.pop(mod, None)

    import cli

    stub = _make_stub_cli([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ])

    # Call the unbound method against our stub.
    cli.HermesCLI.save_conversation(stub, "/save json")

    # File must NOT be in CWD
    cwd_leak = list(work.glob("hermes_conversation_*.json"))
    assert not cwd_leak, f"snapshot leaked to CWD: {cwd_leak}"

    # File MUST be under ~/.hermes/sessions/saved/
    saved_dir = hermes_home / "sessions" / "saved"
    assert saved_dir.is_dir(), "expected saved/ subdirectory to be created"
    files = list(saved_dir.glob("hermes_conversation_*.json"))
    assert len(files) == 1, files

    payload = json.loads(files[0].read_text())
    assert payload["model"] == "test-model"
    # /save now emits the canonical export_session shape: the session id
    # lives under "id" (was "session_id" in the legacy snapshot format).
    assert payload["id"] == "20260101_120000_abc123"
    assert payload["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    # User-facing message must include the absolute path AND the resume hint.
    out = capsys.readouterr().out
    assert str(files[0]) in out, out
    assert "hermes --resume 20260101_120000_abc123" in out, out


def test_save_conversation_empty_history_does_nothing(hermes_home, capsys):
    for mod in [m for m in sys.modules if m.startswith("cli") or m == "hermes_constants"]:
        sys.modules.pop(mod, None)
    import cli

    stub = _make_stub_cli([])
    cli.HermesCLI.save_conversation(stub, "/save json")

    saved_dir = hermes_home / "sessions" / "saved"
    assert not saved_dir.exists() or not list(saved_dir.iterdir())
    out = capsys.readouterr().out
    assert "No conversation to save" in out




def test_save_conversation_bad_format_shows_usage(hermes_home, capsys):
    for mod in [m for m in sys.modules if m.startswith("cli") or m == "hermes_constants"]:
        sys.modules.pop(mod, None)
    import cli

    stub = _make_stub_cli([{"role": "user", "content": "hi"}])
    cli.HermesCLI.save_conversation(stub, "/save pdf")

    saved_dir = hermes_home / "sessions" / "saved"
    assert not saved_dir.exists() or not list(saved_dir.iterdir())
    out = capsys.readouterr().out
    assert "Usage:" in out


@pytest.mark.parametrize("fmt", ["json", "md", "html"])
def test_write_save_triggers_reveal_for_all_formats(hermes_home, tmp_path, monkeypatch, fmt):
    from hermes_cli import cli_session_mixin as csm

    revealed: list[Path] = []
    monkeypatch.setattr(csm, "_reveal_saved_file", lambda p: revealed.append(p) or True)

    target = tmp_path / f"export.{fmt}"
    csm._write_save("sid_1", fmt, str(target), lambda: "content")

    assert target.read_text(encoding="utf-8") == "content"
    assert revealed == [target]


def test_reveal_saved_file_spawns_open_r_on_darwin(tmp_path, monkeypatch):
    from hermes_cli import cli_session_mixin as csm

    target = tmp_path / "export.md"
    target.write_text("hi", encoding="utf-8")

    calls: list[tuple[list[str], dict]] = []

    def fake_popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace()

    monkeypatch.setattr(csm.sys, "platform", "darwin")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(csm.subprocess, "Popen", fake_popen)

    assert csm._reveal_saved_file(target) is True
    assert len(calls) == 1
    assert calls[0][0] == ["open", "-R", str(target)]
    assert calls[0][1]["start_new_session"] is True


def test_reveal_saved_file_skips_off_darwin_and_under_pytest(tmp_path, monkeypatch):
    from hermes_cli import cli_session_mixin as csm

    target = tmp_path / "export.md"
    called = False

    def fail_popen(*_a, **_kw):
        nonlocal called
        called = True
        raise AssertionError("Popen must not run")

    monkeypatch.setattr(csm.subprocess, "Popen", fail_popen)

    # Under pytest (PYTEST_CURRENT_TEST is set by pytest)
    monkeypatch.setattr(csm.sys, "platform", "darwin")
    assert csm._reveal_saved_file(target) is False
    assert not called

    # Off macOS even when PYTEST_CURRENT_TEST is unset
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(csm.sys, "platform", "linux")
    assert csm._reveal_saved_file(target) is False
    assert not called


def test_reveal_saved_file_swallows_oserror(tmp_path, monkeypatch):
    from hermes_cli import cli_session_mixin as csm

    def boom(*_a, **_kw):
        raise FileNotFoundError("open missing")

    monkeypatch.setattr(csm.sys, "platform", "darwin")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(csm.subprocess, "Popen", boom)

    assert csm._reveal_saved_file(tmp_path / "export.html") is False
