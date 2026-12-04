"""Tests for escalate tool display formatting in agent.display."""

import json

from agent.display import build_tool_preview, get_cute_tool_message


def test_build_tool_preview_escalate():
    preview = build_tool_preview("escalate", {"reason": "architectural_uncertainty", "objective": "x"})
    assert preview == "architectural_uncertainty"


def test_get_cute_tool_message_escalate():
    result = json.dumps({
        "ok": True,
        "status": "completed",
        "outcome": "advised",
        "reason": "stalled_progress",
        "model": "google/gemini-4-neon",
        "usage": {"total_tokens": 1281, "cost_usd": 0.0105},
    })
    msg = get_cute_tool_message("escalate", {"reason": "stalled_progress"}, 2.4, result=result)
    assert "escalate" in msg
    assert "stalled_progress" in msg
    assert "google/gemini-4-neon" in msg
    assert "advised" in msg
    assert "1,281 tok" in msg
    assert "$0.0105" in msg
    assert "2.4s" in msg
