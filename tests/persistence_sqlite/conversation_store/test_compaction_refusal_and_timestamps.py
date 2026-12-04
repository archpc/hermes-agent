"""Deterministic regression tests for compaction timestamp preservation and transactional refusal rollback."""

from __future__ import annotations

import json
import sqlite3
import pytest

from persistence_assembly import open_persistence, profile_scope
from persistence.conversation.messages import (
    CONTENT_REFUSED_DISPLAY_KIND,
    CONTENT_REFUSED_METADATA_KEY,
    ConversationRequest,
    HeldCoverage,
    NewMessage,
    TranscriptView,
)
from persistence.core.identity import MessageId
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session

_DISPLAY = ConversationRequest(view=TranscriptView.DISPLAY)


def _db_rows(home, sid: str, *, include_inactive: bool = False) -> list[dict]:
    conn = sqlite3.connect(str(home / "state.db"))
    conn.row_factory = sqlite3.Row
    try:
        where = "session_id = ?" if include_inactive else "session_id = ? AND active = 1"
        rows = conn.execute(f"SELECT * FROM messages WHERE {where} ORDER BY id", (sid,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _seed_turn(store, home, sid: str, text: str, reply: str, *, base_ts: float) -> list[dict]:
    """Insert a user -> assistant(tool_calls) -> tool -> assistant turn with explicit historical timestamps."""
    msgs = [
        {"role": "user", "content": text, "timestamp": base_ts},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_{int(base_ts)}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
            "finish_reason": "tool_calls",
            "timestamp": base_ts + 1.0,
        },
        {
            "role": "tool",
            "tool_call_id": f"call_{int(base_ts)}",
            "tool_name": "terminal",
            "content": f"raw output for {text}",
            "timestamp": base_ts + 2.0,
        },
        {"role": "assistant", "content": reply, "finish_reason": "stop", "timestamp": base_ts + 3.0},
    ]
    for m in msgs:
        store.messages.append(
            sid,
            NewMessage(
                role=m["role"],
                content=m["content"],
                tool_calls=tuple(m["tool_calls"]) if m.get("tool_calls") else None,
                tool_call_id=m.get("tool_call_id"),
                tool_name=m.get("tool_name"),
                finish_reason=m.get("finish_reason"),
                timestamp=m["timestamp"],
            ),
        )
    return _db_rows(home, sid)


@pytest.mark.parametrize("use_proved_coverage", [True, False])
def test_compaction_preserves_historical_timestamps_by_message_uid(tmp_path, use_proved_coverage):
    """In-place compaction must preserve original timestamps on carried user, assistant, and tool rows
    even when live dicts lack 'timestamp' and even when tool content was pruned/demoted."""
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        sid = "sess-ts-preserve"
        seed_session(store, sid, "local", model="anthropic/claude-sonnet-5.5")
        t0 = 1700000000.0
        _seed_turn(store, tmp_path, sid, "turn 1", "answer 1", base_ts=t0)
        _seed_turn(store, tmp_path, sid, "turn 2", "answer 2", base_ts=t0 + 100.0)

        before = _db_rows(tmp_path, sid)
        orig_ts_by_uid = {r["message_uid"]: r["timestamp"] for r in before}
        assert len(orig_ts_by_uid) == 8

        # Build compacted replacement: keep turn 1 user + turn 2 (with pruned tool content and NO timestamp on assistant/tool)
        t1_user = before[0]
        t2_rows = before[4:]
        replacement = [
            NewMessage(role="user", content=t1_user["content"], message_uid=t1_user["message_uid"], timestamp=t1_user["timestamp"]),
            NewMessage(role="assistant", content="[CONTEXT COMPACTION] summary", compressed_summary=True),
            NewMessage(role="user", content=t2_rows[0]["content"], message_uid=t2_rows[0]["message_uid"], timestamp=t2_rows[0]["timestamp"]),
            NewMessage(
                role="assistant",
                content="",
                tool_calls=tuple(json.loads(t2_rows[1]["tool_calls"])),
                finish_reason="tool_calls",
                message_uid=t2_rows[1]["message_uid"],
                timestamp=None,  # live assistant dict lacks timestamp
            ),
            NewMessage(
                role="tool",
                tool_call_id=t2_rows[2]["tool_call_id"],
                tool_name=t2_rows[2]["tool_name"],
                content="[terminal output demoted at compaction]",  # rewritten content; matched by message_uid
                message_uid=t2_rows[2]["message_uid"],
                timestamp=None,  # live tool dict lacks timestamp
            ),
            NewMessage(
                role="assistant",
                content=t2_rows[3]["content"],
                finish_reason="stop",
                message_uid=t2_rows[3]["message_uid"],
                timestamp=None,  # live assistant dict lacks timestamp
            ),
        ]

        coverage = HeldCoverage(covered_ids=tuple(MessageId(r["id"]) for r in before)) if use_proved_coverage else None
        store.messages.compact(sid, replacement, carried_tail_count=4, coverage=coverage)

        after = _db_rows(tmp_path, sid)
        after_by_uid = {r["message_uid"]: r for r in after}
        for orig_row in (t1_user, *t2_rows):
            carried = after_by_uid[orig_row["message_uid"]]
            assert carried["timestamp"] == pytest.approx(orig_ts_by_uid[orig_row["message_uid"]]), (
                f"role={orig_row['role']} timestamp rewritten: got {carried['timestamp']}, expected {orig_ts_by_uid[orig_row['message_uid']]}"
            )
    finally:
        store.close()


def test_post_compaction_refusal_rolls_back_compaction_and_refused_turn_atomically(tmp_path):
    """When an in-place compaction commits mid-turn and the immediately following model call is
    refused (content_policy_blocked), retain_refused_turn_for_display with compaction_rollback
    atomically restores the pre-compaction active set and system prompt, deactivates the failed
    compaction rows, and retains only the refused user turn for display."""
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        sid = "sess-compaction-rb"
        seed_session(store, sid, "local", model="anthropic/claude-sonnet-5.5", system_prompt="OLD PROMPT")
        t0 = 1700001000.0
        _seed_turn(store, tmp_path, sid, "turn 1 ok", "answer 1 ok", base_ts=t0)
        # Current turn that will trigger compaction then be refused
        store.messages.append(sid, NewMessage(role="user", content="turn 2 refused", timestamp=t0 + 200.0))

        pre_active_ids = [int(i) for i in store.messages.active_message_ids(sid)]
        refused_user_id = pre_active_ids[-1]
        assert len(pre_active_ids) == 5

        # Mid-turn in-place compaction commits + updates system prompt
        store.messages.compact(
            sid,
            [
                NewMessage(role="assistant", content="[CONTEXT COMPACTION] poisoned summary", compressed_summary=True),
                NewMessage(role="user", content="turn 2 refused", timestamp=t0 + 200.0),
            ],
            carried_tail_count=1,
        )
        store.sessions.update_system_prompt(sid, "DRIFTED NEW PROMPT")
        compacted_row_ids = [int(i) for i in store.messages.active_message_ids(sid)]
        assert len(compacted_row_ids) == 2

        # Immediate post-compaction refusal triggers atomic rollback + refused-turn retention
        ok = store.messages.retain_refused_turn_for_display(
            sid,
            notice="Refused by safety filter",
            boundary_row_id=MessageId(refused_user_id),
            compaction_rollback={
                "pre_active_ids": pre_active_ids,
                "compacted_row_ids": compacted_row_ids,
                "pre_system_prompt": "OLD PROMPT",
            },
        )
        assert ok is True

        # Model-visible active rows must be exactly the clean pre-compaction turn 1 (4 rows),
        # with NO poisoned compaction summary and NO refused turn 2.
        live_after = _db_rows(tmp_path, sid)
        assert [r["id"] for r in live_after] == pre_active_ids[:4]
        assert not any(r["_compressed_summary"] for r in live_after)

        # System prompt restored
        sess = store.sessions.get(sid)
        assert sess is not None and sess.system_prompt == "OLD PROMPT"

        # Failed compaction rows were rolled back (deleted, leaving no ghost rewound rows)
        all_rows = _db_rows(tmp_path, sid, include_inactive=True)
        by_id = {r["id"]: r for r in all_rows}
        for cid in compacted_row_ids:
            assert cid not in by_id

        # Refused user row is inactive for model, compacted=1 for display with content_refused metadata
        refused_row = by_id[refused_user_id]
        assert refused_row["active"] == 0 and refused_row["compacted"] == 1
        assert refused_row["display_kind"] == CONTENT_REFUSED_DISPLAY_KIND
        assert json.loads(refused_row["display_metadata"]).get(CONTENT_REFUSED_METADATA_KEY) == {"notice": "Refused by safety filter"}
        display = conversation(store, sid, _DISPLAY)
        assert display[-1]["content"] == "turn 2 refused"
        assert display[-1]["display_kind"] == CONTENT_REFUSED_DISPLAY_KIND
    finally:
        store.close()


def test_refused_async_delegation_notice_never_rewinds_prior_accepted_human_turn(tmp_path):
    """If an internal async_delegation_complete notice hits content_policy_blocked without an
    explicit boundary_row_id, retain_refused_turn_for_display must rewind ONLY the trailing notice
    and never wipe the previous accepted human turn."""
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        sid = "sess-notice-refusal"
        seed_session(store, sid, "local", model="anthropic/claude-sonnet-5.5")
        t0 = 1700002000.0
        _seed_turn(store, tmp_path, sid, "accepted human turn", "accepted reply", base_ts=t0)
        store.messages.append(
            sid,
            NewMessage(
                role="user",
                content="[ASYNC DELEGATION BATCH COMPLETE — deleg_ad0a51f3] summary",
                display_kind="async_delegation_complete",
                timestamp=t0 + 50.0,
            ),
        )
        before_ids = [int(i) for i in store.messages.active_message_ids(sid)]
        assert len(before_ids) == 5

        ok = store.messages.retain_refused_turn_for_display(sid, notice="Refused", boundary_row_id=None)
        assert ok is True

        after_ids = [int(i) for i in store.messages.active_message_ids(sid)]
        assert after_ids == before_ids[:4], "prior accepted human turn was erroneously rewound"
    finally:
        store.close()
