"""A markdown transcript keeps the assistant's tool calls, not just their results."""

from hermes_cli.session_export import render_sessions_export

SESSION = {
    "id": "s-toolcalls",
    "model": "m",
    "messages": [
        {"role": "user", "content": "list the files", "timestamp": 1700000000},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "bash", "arguments": "{\"cmd\": \"ls -la\"}"}},
        ]},
        {"role": "tool", "tool_name": "bash", "tool_call_id": "call_1",
         "content": "total 0\nfile1", "timestamp": 1700000001},
        {"role": "assistant", "content": "Two files.", "timestamp": 1700000002},
    ],
}


def test_markdown_transcript_names_each_tool_call_and_its_arguments():
    text = render_sessions_export([SESSION], fmt="markdown")

    assert '"name": "bash"' in text
    assert "ls -la" in text
    assert "total 0" in text  # the result stays


def test_markdown_transcript_keeps_a_tool_call_with_no_text():
    """The old renderer emitted an empty Assistant heading; the call itself is the content."""
    text = render_sessions_export([SESSION], fmt="markdown")

    assert "## Assistant\n\n\n" not in text
    assert "```json" in text


def test_markdown_transcript_fences_tool_call_json_that_contains_a_fence():
    session = {"id": "s", "messages": [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c", "type": "function",
             "function": {"name": "write", "arguments": "{\"text\": \"```\\nx\\n```\"}"}},
        ]},
    ]}

    text = render_sessions_export([session], fmt="markdown")

    assert "````json" in text  # fence grew past the embedded run
