"""Selection + rendering for ``/copy session`` and ``/copy turns``."""

import json

import pytest

from hermes_cli.session_copy import CopyError, parse_copy_args, render_copy


def _store(path):
    from hermes_state import SessionDB

    db = SessionDB(db_path=path)
    db.create_session("s1", "cli", model="m")
    for i in range(1, 5):
        db.append_message("s1", "user", f"q{i}", timestamp=1000.0 + i * 10)
        db.append_message("s1", "assistant", f"a{i}", timestamp=1000.0 + i * 10 + 1)
        db.append_message("s1", "tool", f"out{i}", tool_name="bash", timestamp=1000.0 + i * 10 + 2)
    return db


def _payload(db, arg):
    return render_copy(db, "s1", parse_copy_args(arg))


# ── parsing ────────────────────────────────────────────────────────────────

def test_session_defaults_to_markdown():
    opts = parse_copy_args("session")

    assert (opts.scope, opts.fmt) == ("session", "md")


def test_turns_defaults_to_plain_text():
    opts = parse_copy_args("turns 2")

    assert (opts.scope, opts.fmt, opts.last_turns) == ("turns", "text", 2)


def test_turns_accepts_a_range():
    opts = parse_copy_args("turns 2..4")

    assert (opts.turn_start, opts.turn_end) == (2, 4)


def test_flags_parse_in_any_order():
    opts = parse_copy_args("session --redact --format text --no-tools --assistant-only")

    assert (opts.fmt, opts.redact, opts.include_tools) == ("text", True, False)
    assert opts.roles == frozenset({"assistant"})


@pytest.mark.parametrize("arg", ["session --format xml", "turns 4..2", "turns 0", "turns 1..0",
                                 "session --user-only --assistant-only", "turns 1..2..3"])
def test_bad_arguments_raise_copy_error(arg):
    with pytest.raises(CopyError):
        parse_copy_args(arg)


# ── selection ──────────────────────────────────────────────────────────────

def test_session_copies_every_display_row(tmp_path):
    db = _store(tmp_path / "state.db")
    try:
        payload = _payload(db, "session")
    finally:
        db.close()

    assert payload.stats["messages"] == 12
    assert payload.stats["turns"] == 4
    assert "a1" in payload.text and "a4" in payload.text


def test_last_n_turns_keeps_their_followers(tmp_path):
    db = _store(tmp_path / "state.db")
    try:
        payload = _payload(db, "turns 2")
    finally:
        db.close()

    assert "a3" in payload.text and "a4" in payload.text
    assert "q1" not in payload.text
    assert payload.stats["turns"] == 2


def test_turn_range_is_inclusive_and_ordered(tmp_path):
    db = _store(tmp_path / "state.db")
    try:
        payload = _payload(db, "turns 2..3")
    finally:
        db.close()

    assert "q2" in payload.text and "q3" in payload.text
    assert "q1" not in payload.text and "q4" not in payload.text
    assert payload.text.index("q2") < payload.text.index("q3")


def test_turn_with_nothing_after_the_user_row_still_copies(tmp_path):
    from hermes_state import SessionDB

    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("s2", "cli")
    db.append_message("s2", "user", "only question")
    try:
        payload = render_copy(db, "s2", parse_copy_args("turns 1"))
    finally:
        db.close()

    assert "only question" in payload.text
    assert payload.stats["messages"] == 1


def test_leading_rows_before_the_first_user_turn_ride_with_turn_one(tmp_path):
    from hermes_state import SessionDB

    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("s3", "cli")
    db.append_message("s3", "assistant", "preamble")
    db.append_message("s3", "user", "q1")
    db.append_message("s3", "assistant", "a1")
    try:
        first = render_copy(db, "s3", parse_copy_args("turns 1..1"))
        with pytest.raises(CopyError):
            render_copy(db, "s3", parse_copy_args("turns 2"))  # one turn only
    finally:
        db.close()

    assert "preamble" in first.text
    assert "a1" in first.text


# ── filters, redaction, formats ────────────────────────────────────────────

def test_no_tools_drops_results_and_reports_the_omission(tmp_path):
    db = _store(tmp_path / "state.db")
    try:
        payload = _payload(db, "session --no-tools")
    finally:
        db.close()

    assert "out1" not in payload.text
    assert payload.stats["filtered"] == 4


def test_role_filter_keeps_only_the_requested_side(tmp_path):
    db = _store(tmp_path / "state.db")
    try:
        payload = _payload(db, "session --user-only")
    finally:
        db.close()

    assert "q1" in payload.text
    assert "a1" not in payload.text and "out1" not in payload.text


def test_redaction_scrubs_a_token_from_a_tool_result(tmp_path):
    from hermes_state import SessionDB

    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("s4", "cli")
    db.append_message("s4", "user", "show the key")
    db.append_message("s4", "tool", "OPENAI_API_KEY=sk-proj-4Hd8Kq2Lm3Np5Rt7Vw9Xy1Za3Bc5De7Fg9",
                      tool_name="bash")
    try:
        raw = render_copy(db, "s4", parse_copy_args("session"))
        clean = render_copy(db, "s4", parse_copy_args("session --redact"))
    finally:
        db.close()

    assert "sk-proj-4Hd8Kq2Lm3Np5Rt7Vw9Xy1Za3Bc5De7Fg9" in raw.text
    assert "sk-proj-4Hd8Kq2Lm3Np5Rt7Vw9Xy1Za3Bc5De7Fg9" not in clean.text


def test_json_carries_the_selected_rows_and_the_counts(tmp_path):
    db = _store(tmp_path / "state.db")
    try:
        payload = _payload(db, "turns 1 --format json")
    finally:
        db.close()

    data = json.loads(payload.text)
    assert data["session"]["id"] == "s1"
    assert data["copy"]["turns"] == 1
    assert [m["role"] for m in data["messages"]][1] == "assistant"
    assert data["copy"]["messages"] == len(data["messages"])


def test_session_with_no_rows_is_an_error_not_an_empty_clipboard(tmp_path):
    from hermes_state import SessionDB

    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("empty", "cli")
    try:
        with pytest.raises(CopyError):
            render_copy(db, "empty", parse_copy_args("session"))
    finally:
        db.close()


def test_in_memory_history_is_used_when_the_store_has_no_row():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    payload = render_copy(None, "ephemeral", parse_copy_args("session"), history=history)

    assert "hello" in payload.text
    assert payload.stats["messages"] == 2
