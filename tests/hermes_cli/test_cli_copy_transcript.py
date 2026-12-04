"""``/copy session`` and ``/copy turns`` through the CLI handler: routing, wording, fallbacks."""

import base64
import contextlib
import io
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from cli import HermesCLI


def _store(path):
    from hermes_state import SessionDB

    db = SessionDB(db_path=path)
    db.create_session("s1", "cli", model="m")
    for i in range(1, 4):
        db.append_message("s1", "user", f"question {i}", timestamp=1000.0 + i * 10)
        db.append_message("s1", "assistant", f"answer {i}", timestamp=1000.0 + i * 10 + 1)
    return db


def _make_cli(db):
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj.config = {}
    cli_obj.agent = None
    cli_obj.conversation_history = []
    cli_obj.session_id = "s1"
    cli_obj._session_db = db
    cli_obj._app = None
    cli_obj._pending_input = MagicMock()
    cli_obj._write_osc52_clipboard = MagicMock()
    return cli_obj


def _run(cli_obj, command):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli_obj.process_command(command)
    return out.getvalue()


def _native(returncode=0, pasted="SENTINEL"):
    """patch both halves of the native route; the read-back echoes unless overridden."""
    return (patch("hermes_cli.clipboard.write_clipboard_text", return_value=returncode == 0),
            patch("hermes_cli.clipboard.read_clipboard_text", return_value=pasted))


def test_copy_session_native_verified_reports_a_confirmed_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = _store(tmp_path / "state.db")
    cli_obj = _make_cli(db)
    try:
        written = []
        with patch("hermes_cli.clipboard.write_clipboard_text",
                   side_effect=lambda text: written.append(text) or True), \
             patch("hermes_cli.clipboard.read_clipboard_text", side_effect=lambda: written[-1]):
            out = _run(cli_obj, "/copy session")
    finally:
        db.close()

    assert "question 1" in written[0] and "answer 3" in written[0]
    assert "Copied" in out and "verified" in out


def test_copy_turns_two_copies_only_the_last_two(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = _store(tmp_path / "state.db")
    cli_obj = _make_cli(db)
    try:
        written = []
        with patch("hermes_cli.clipboard.write_clipboard_text",
                   side_effect=lambda text: written.append(text) or True), \
             patch("hermes_cli.clipboard.read_clipboard_text", side_effect=lambda: written[-1]):
            _run(cli_obj, "/copy turns 2")
    finally:
        db.close()

    assert "question 2" in written[0] and "answer 3" in written[0]
    assert "question 1" not in written[0]


def test_an_unconfirmed_write_is_not_reported_as_copied(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = _store(tmp_path / "state.db")
    cli_obj = _make_cli(db)
    try:
        with patch("hermes_cli.clipboard.write_clipboard_text", return_value=True), \
             patch("hermes_cli.clipboard.read_clipboard_text", return_value="different"):
            out = _run(cli_obj, "/copy session")
    finally:
        db.close()

    assert "unconfirmed" in out.lower()
    assert "Copied" not in out


def test_ssh_uses_osc52_and_says_delivery_is_unconfirmed(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = _store(tmp_path / "state.db")
    cli_obj = _make_cli(db)
    try:
        with patch("hermes_cli.clipboard.is_remote_shell_session", return_value=True), \
             patch("hermes_cli.clipboard.write_clipboard_text") as native:
            out = _run(cli_obj, "/copy session")
    finally:
        db.close()

    native.assert_not_called()
    cli_obj._write_osc52_clipboard.assert_called_once()
    assert "OSC 52" in out and "acknowledge" in out


def test_oversized_ssh_payload_writes_a_file_and_names_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_state import SessionDB

    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("s1", "cli")
    db.append_message("s1", "user", "x" * 40_000)
    cli_obj = _make_cli(db)
    try:
        with patch("hermes_cli.clipboard.is_remote_shell_session", return_value=True):
            out = _run(cli_obj, "/copy session")
    finally:
        db.close()

    cli_obj._write_osc52_clipboard.assert_not_called()
    saved = list((tmp_path / "sessions" / "saved").glob("hermes_copy_s1_*.md"))
    assert len(saved) == 1
    assert str(saved[0]) in out
    assert "x" * 40_000 in saved[0].read_text(encoding="utf-8")


def test_file_flag_writes_the_transcript_and_skips_the_clipboard(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = _store(tmp_path / "state.db")
    cli_obj = _make_cli(db)
    target = tmp_path / "out" / "transcript.md"
    try:
        with patch("hermes_cli.clipboard.write_clipboard_text") as native:
            out = _run(cli_obj, f"/copy session --file {target}")
    finally:
        db.close()

    native.assert_not_called()
    assert target.exists() and "answer 3" in target.read_text(encoding="utf-8")
    assert str(target) in out


def test_bad_arguments_print_usage_and_touch_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = _store(tmp_path / "state.db")
    cli_obj = _make_cli(db)
    try:
        with patch("hermes_cli.clipboard.write_clipboard_text") as native:
            out = _run(cli_obj, "/copy turns 9..2")
    finally:
        db.close()

    native.assert_not_called()
    assert "/copy session" in out


def test_redact_flag_scrubs_the_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_state import SessionDB

    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("s1", "cli")
    db.append_message("s1", "user", "show it")
    db.append_message("s1", "tool", "OPENAI_API_KEY=sk-proj-4Hd8Kq2Lm3Np5Rt7Vw9Xy1Za3Bc5De7Fg9",
                      tool_name="bash")
    cli_obj = _make_cli(db)
    try:
        written = []
        with patch("hermes_cli.clipboard.write_clipboard_text",
                   side_effect=lambda text: written.append(text) or True), \
             patch("hermes_cli.clipboard.read_clipboard_text", side_effect=lambda: written[-1]):
            _run(cli_obj, "/copy session --redact")
    finally:
        db.close()

    assert "sk-proj-4Hd8Kq2Lm3Np5Rt7Vw9Xy1Za3Bc5De7Fg9" not in written[0]
