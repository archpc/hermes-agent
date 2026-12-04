"""Deterministic regression tests for content_policy_blocked attribution, refusal rollback payload,
and non-misleading gateway refusal logging."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import agent.conversation_loop
import gateway.run
from agent.turn_failure_copy import content_policy_copy
from agent.turn_truncation import handle_content_policy_refusal


def test_content_policy_copy_distinguishes_multi_model_portal_without_details():
    """For multi-model routing portals (Nous, OpenRouter) with no native refusal text, copy must
    not blame the portal's own safety filter exclusively."""
    msg = content_policy_copy(
        label="Nous Portal",
        summary="the model returned no explanation",
        model="anthropic/claude-sonnet-5.5",
        provider="nous",
        has_provider_reason=False,
    )
    assert "Nous Portal's safety filter" not in msg
    assert "anthropic/claude-sonnet-5.5 (via Nous Portal)" in msg

    # Direct provider keeps direct attribution
    direct = content_policy_copy(
        label="Anthropic",
        summary="the model returned no explanation",
        model="claude-sonnet-5.5",
        provider="anthropic",
        has_provider_reason=False,
    )
    assert "Anthropic's safety filter" in direct


def test_handle_content_policy_refusal_attaches_compaction_rollback_without_retry():
    """When an unvalidated in-place compaction was committed this turn and the next call returns
    finish_reason=content_filter, handle_content_policy_refusal must NOT retry, must preserve the
    refusal verdict, and must attach compaction_rollback + clean pre-compaction history."""
    from agent.transports import get_transport

    pre_messages = [
        {"role": "user", "content": "turn 1", "_row_id": 10, "_db_persisted": True},
        {"role": "assistant", "content": "answer 1", "_row_id": 11, "_db_persisted": True},
        {"role": "user", "content": "turn 2 refused", "_row_id": 12, "_db_persisted": True},
    ]
    agent = SimpleNamespace(
        model="anthropic/claude-sonnet-5.5",
        provider="nous",
        api_mode="chat_completions",
        _is_anthropic_oauth=False,
        _get_transport=lambda: get_transport("chat_completions"),
        session_id="sess-1",
        log_prefix="",
        _session_db=None,
        thinking_callback=None,
        _unvalidated_compaction_rollback={
            "session_id": "sess-1",
            "pre_active_ids": [10, 11, 12],
            "compacted_row_ids": [20, 21],
            "pre_system_prompt": "OLD PROMPT",
            "pre_messages": pre_messages,
        },
        _extract_reasoning=lambda r: "",
        _invoke_api_request_error_hook=MagicMock(),
        _has_pending_fallback=lambda: False,
        _try_activate_fallback=MagicMock(return_value=False),
        _flush_status_buffer=MagicMock(),
        _emit_diagnostic_status=MagicMock(),
        _cleanup_task_resources=MagicMock(),
        _buffer_diagnostic_status=MagicMock(),
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", refusal=None, tool_calls=None), finish_reason="content_filter")],
        stop_reason=None,
    )
    compacted_messages = [
        {"role": "assistant", "content": "[CONTEXT COMPACTION] summary", "_compressed_summary": True, "_row_id": 20},
        {"role": "user", "content": "turn 2 refused", "_row_id": 21},
    ]

    verdict = handle_content_policy_refusal(
        agent,
        response,
        SimpleNamespace(),
        thinking_spinner=None,
        messages=compacted_messages,
        api_messages=compacted_messages,
        api_kwargs={},
        active_system_prompt="NEW PROMPT",
        conversation_history=compacted_messages,
        api_call_count=1,
        effective_task_id="t1",
        turn_id="turn1",
        api_request_id="req1",
        api_start_time=0.0,
        retry_count=0,
        max_retries=3,
        current_turn_user_idx=1,
    )

    assert verdict.action == "return"
    assert verdict.result is not None
    assert verdict.result["failure_reason"] == "content_policy_blocked"
    assert verdict.result["failure_retryable"] is False
    assert verdict.result["refused_turn_boundary_row_id"] == 12
    assert verdict.result["compaction_rollback"] == {
        "pre_active_ids": [10, 11, 12],
        "compacted_row_ids": [20, 21],
        "pre_system_prompt": "OLD PROMPT",
    }
    # Clean pre-compaction, pre-refusal history returned for in-memory surfaces
    assert [m["content"] for m in verdict.result["messages"]] == ["turn 1", "answer 1"]
    assert "anthropic/claude-sonnet-5.5 (via Nous Portal)" in verdict.result["final_response"]
    assert agent._unvalidated_compaction_rollback is None


def test_gateway_failure_classification_does_not_log_transient_persist_on_content_policy(caplog):
    """content_policy_blocked must not log 'Transient agent failure — persisting user message'."""
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin

    class Dummy(GatewayTurnPersistenceMixin):
        pass

    dummy = Dummy()
    agent_result = {"failed": True, "failure_reason": "content_policy_blocked", "final_response": "refused"}
    session_entry = SimpleNamespace(session_id="sess-cp")

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        dummy._hmwa_classify_turn_failure(agent_result, history=[], session_entry=session_entry)

    messages = [r.getMessage() for r in caplog.records]
    assert any("Content-policy refusal" in m for m in messages)
    assert not any("Transient agent failure" in m for m in messages)


def test_managed_worker_round_trips_compaction_rollback_and_rejects_malformed():
    """agent/managed_worker.py must preserve compaction_rollback (including >4096-char system prompt)
    across result_frame -> accept_result, and reject malformed rollback payloads."""
    import pytest
    from agent.managed_worker import accept_result, result_frame

    big_prompt = "P" * 10000
    raw = {
        "final_response": "⚠️ refused",
        "failed": True,
        "failure_reason": "content_policy_blocked",
        "failure_retryable": False,
        "refused_turn_boundary_row_id": 12,
        "compaction_rollback": {
            "pre_active_ids": [10, 11, 12],
            "compacted_row_ids": [20, 21],
            "pre_system_prompt": big_prompt,
        },
    }
    frame = result_frame(raw)
    accepted, _usage = accept_result(frame)
    assert accepted["compaction_rollback"] == raw["compaction_rollback"]

    bad = dict(frame, compaction_rollback={"pre_active_ids": ["bad"], "compacted_row_ids": [20]})
    with pytest.raises(ValueError, match="invalid_worker_result"):
        accept_result(bad)
