"""/save md follows a compression rotation: the parent's turns stay, and the copied tail is not doubled."""

import contextlib
import io
from datetime import datetime
from types import SimpleNamespace

import pytest


def _rotated_store(path):
    """Parent p1 ended by compression; child c1 carries the summary and a COPY of the protected tail."""
    from hermes_state import SessionDB

    db = SessionDB(db_path=path)
    db.create_session("p1", "cli")
    for i in range(1, 5):
        db.append_message("p1", "user", f"question {i}", timestamp=1000.0 + i * 10)
        db.append_message("p1", "assistant", f"answer {i}", timestamp=1000.0 + i * 10 + 1)
    db.end_session("p1", end_reason="compression")
    db.create_session("c1", "cli", parent_session_id="p1")
    db.append_message("c1", "user", "[CONTEXT COMPACTION] summary", timestamp=1051.0)
    db.append_message("c1", "user", "question 4", timestamp=1040.0)  # same content and timestamp
    db.append_message("c1", "assistant", "answer 4", timestamp=1041.0)
    db.append_message("c1", "user", "question 5", timestamp=1060.0)
    db.append_message("c1", "assistant", "answer 5", timestamp=1061.0)
    return db


def _cli_save(db, fmt, out, session_id):
    import cli

    stub = SimpleNamespace(_session_db=db, session_id=session_id, conversation_history=[], model="m",
                           session_start=datetime(2026, 1, 1))
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        cli.HermesCLI.save_conversation(stub, f"/save {fmt} {out}")
    return out.read_text(encoding="utf-8") if out.exists() else printed.getvalue()


def test_markdown_transcript_spans_the_compression_lineage(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = _rotated_store(tmp_path / "state.db")
    try:
        text = _cli_save(db, "md", tmp_path / "saved.md", "c1")
    finally:
        db.close()

    for i in range(1, 6):
        assert f"answer {i}" in text, f"turn {i} missing from the transcript"
    assert "[CONTEXT COMPACTION] summary" in text


def test_markdown_transcript_does_not_double_the_copied_tail(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = _rotated_store(tmp_path / "state.db")
    try:
        text = _cli_save(db, "md", tmp_path / "saved.md", "c1")
    finally:
        db.close()

    assert text.count("answer 4") == 1
    assert text.count("question 4") == 1


def test_transcript_load_reports_the_lineage_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_cli.session_export import load_save_snapshot

    db = _rotated_store(tmp_path / "state.db")
    try:
        data = load_save_snapshot(db, "c1", "md")
    finally:
        db.close()

    assert data["lineage_session_ids"] == ["p1", "c1"]
    assert data["message_count"] == len(data["messages"])
    assert [m["role"] for m in data["messages"]][:2] == ["user", "assistant"]


@pytest.mark.parametrize("fmt", ["md", "html"])
def test_every_transcript_format_follows_the_lineage(tmp_path, monkeypatch, fmt):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = _rotated_store(tmp_path / "state.db")
    try:
        text = _cli_save(db, fmt, tmp_path / f"saved.{fmt}", "c1")
    finally:
        db.close()

    assert "answer 1" in text and "answer 5" in text
