"""Plain-text transcripts: readable pasted into an editor, no markdown scaffolding."""

from hermes_cli.session_export import render_sessions_export

SESSION = {
    "id": "s-text",
    "model": "m",
    "messages": [
        {"role": "user", "content": "run it", "timestamp": 1700000000},
        {"role": "assistant", "content": "on it", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\": \"ls\"}"}}]},
        {"role": "tool", "tool_name": "bash", "content": "a.txt", "timestamp": 1700000001},
        {"role": "assistant", "content": "done", "timestamp": 1700000002},
    ],
}


def test_text_transcript_labels_each_role():
    text = render_sessions_export([SESSION], fmt="text")

    assert "--- User" in text
    assert "--- Assistant" in text
    assert "--- Tool: bash" in text


def test_text_transcript_keeps_tool_calls_and_results():
    text = render_sessions_export([SESSION], fmt="text")

    assert "bash" in text and "ls" in text
    assert "a.txt" in text


def test_text_transcript_has_no_markdown_fences_or_html():
    text = render_sessions_export([SESSION], fmt="text")

    assert "```" not in text
    assert "<details>" not in text


def test_text_transcript_still_carries_the_session_header():
    text = render_sessions_export([SESSION], fmt="text")

    assert "s-text" in text
    assert "Messages: 4" not in text  # message_count is a DB field, not derived here
