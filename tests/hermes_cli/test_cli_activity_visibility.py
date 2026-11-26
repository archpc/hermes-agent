"""Regression tests for CLI activity visibility, live status telemetry, and suffix preservation."""

from __future__ import annotations

import inspect
import time
from types import SimpleNamespace

import pytest

from cli import HermesCLI
from hermes_cli.cli_modern_layout import activity_text, top_rule_fragments


def _make_cli(**overrides) -> HermesCLI:
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj._modern_layout = True
    cli_obj._agent_running = True
    cli_obj._command_running = False
    cli_obj._command_status = ""
    cli_obj._spinner_text = ""
    cli_obj._activity_phase = ""
    cli_obj._phase_start_time = 0.0
    cli_obj._tool_start_time = 0.0
    cli_obj._active_tools = []
    cli_obj._last_completed_tool = ""
    cli_obj._last_event_time = 0.0
    cli_obj._pending_tool_info = {}
    cli_obj._last_scrollback_tool = ""
    cli_obj._spinner_token_flow_enabled = True
    cli_obj._turn_token_baseline = 0
    cli_obj._prompt_start_time = time.time() - 10.0
    cli_obj._app = None
    cli_obj.tool_progress_mode = "off"
    cli_obj.show_timestamps = False
    cli_obj.final_response_markdown = "raw"
    cli_obj.show_reasoning = False
    cli_obj.reasoning_full = False
    cli_obj.agent = SimpleNamespace(session_output_tokens=547, _mute_notification_reply=False)
    cli_obj._reset_stream_state()
    cli_obj._invalidate = lambda **kw: None
    cli_obj._get_tui_terminal_width = lambda: 100
    cli_obj._get_status_bar_session_title = lambda: "audit session"
    for k, v in overrides.items():
        setattr(cli_obj, k, v)
    return cli_obj


class TestActivityStateAndToolLifecycle:
    def test_init_ui_state_initializes_visibility_fields(self):
        cli_obj = HermesCLI.__new__(HermesCLI)
        cli_obj._init_ui_state()
        assert cli_obj._activity_phase == ""
        assert cli_obj._phase_start_time == 0.0
        assert cli_obj._active_tools == []
        assert cli_obj._last_completed_tool == ""
        assert cli_obj._last_event_time == 0.0

    def test_tool_completed_last_tool_transitions_to_waiting_with_last_label(self):
        cli_obj = _make_cli()
        cli_obj._on_tool_progress("tool.started", function_name="read_file", preview="read_file foo.py")
        assert cli_obj._activity_phase == "tool"
        assert len(cli_obj._active_tools) == 1
        assert cli_obj._last_event_time > 0.0
        assert "read_file foo.py" in cli_obj._spinner_text

        cli_obj._on_tool_progress("tool.completed", function_name="read_file", duration=0.4)
        assert cli_obj._active_tools == []
        assert cli_obj._spinner_text == ""
        assert cli_obj._tool_start_time == 0.0
        assert cli_obj._activity_phase == "waiting"
        assert "read_file foo.py" in cli_obj._last_completed_tool
        assert activity_text(cli_obj).startswith("Waiting for model · last: ")
        assert "read_file foo.py" in activity_text(cli_obj)

    def test_parallel_tools_pop_and_display_remaining_active_count(self):
        cli_obj = _make_cli()
        cli_obj._on_tool_progress("tool.started", function_name="read_file", preview="read a.py")
        cli_obj._on_tool_progress("tool.started", function_name="terminal", preview="$ pytest")
        cli_obj._on_tool_progress("tool.started", function_name="grep", preview="grep foo")
        assert len(cli_obj._active_tools) == 3
        assert "(+2 active)" in cli_obj._spinner_text

        cli_obj._on_tool_progress("tool.completed", function_name="read_file", duration=0.2)
        assert len(cli_obj._active_tools) == 2
        assert cli_obj._activity_phase == "tool"
        assert "(+1 active)" in cli_obj._spinner_text
        assert "$ pytest" in cli_obj._spinner_text

        cli_obj._on_tool_progress("tool.completed", function_name="terminal", duration=0.5)
        assert len(cli_obj._active_tools) == 1
        assert "(+" not in cli_obj._spinner_text
        assert "grep foo" in cli_obj._spinner_text

    def test_tool_progress_displays_when_multiple_tools_active(self):
        cli_obj = _make_cli()
        cli_obj._on_tool_progress("tool.started", function_name="mcp_search", preview="searching")
        cli_obj._on_tool_progress("tool.started", function_name="terminal", preview="$ sleep 5")
        prev_ev = cli_obj._last_event_time
        cli_obj._show_tool_progress("tool.progress", "mcp_search", "fetching page 2", 42)
        assert cli_obj._last_event_time >= prev_ev
        assert cli_obj._spinner_text.startswith("mcp_search")
        assert "42%" in cli_obj._spinner_text
        assert "fetching page 2" in cli_obj._spinner_text


class TestStreamingAndStatusCallbacks:
    def test_emit_stream_text_clears_stale_ellipsis_preview_on_newline(self, monkeypatch):
        import cli as climod

        monkeypatch.setattr(climod, "_cprint", lambda *_a, **_kw: None)
        cli_obj = _make_cli()
        long_partial = "word " * 20  # >= 80 chars, no newline
        cli_obj._emit_stream_text(long_partial)
        assert cli_obj._activity_phase == "streaming"
        assert cli_obj._spinner_text.startswith("… ")
        assert cli_obj._last_event_time > 0.0

        cli_obj._emit_stream_text("done.\n")
        assert cli_obj._activity_phase == "streaming"
        assert cli_obj._spinner_text == ""

    def test_on_status_updates_phase_spinner_and_event_time(self):
        cli_obj = _make_cli()
        cli_obj._on_status("compacting", "Compacting conversation history…")
        assert cli_obj._activity_phase == "compacting"
        assert cli_obj._spinner_text == "Compacting conversation history…"
        assert cli_obj._last_event_time > 0.0

        cli_obj._on_status("compacted", "Compacted 12 messages")
        assert cli_obj._activity_phase == "waiting"
        assert cli_obj._spinner_text == "Compacted 12 messages"

        cli_obj._on_status("lifecycle", "Reconnecting to provider…")
        assert cli_obj._activity_phase == "status"
        assert cli_obj._spinner_text == "Reconnecting to provider…"

    def test_status_callback_wired_in_agent_setup(self):
        from hermes_cli import cli_agent_setup_mixin

        src = inspect.getsource(cli_agent_setup_mixin)
        assert "status_callback=self._on_status" in src


class TestTopRuleFragmentsAndElapsedTelemetry:
    @pytest.mark.parametrize("width", [60, 100, 160])
    def test_long_tool_preview_never_clips_elapsed_or_token_flow(self, width):
        from cli import format_duration_compact

        now_mono = time.monotonic()
        cli_obj = _make_cli(
            _spinner_text="💻 " + ("very-long-command-argument-" * 10),
            _prompt_start_time=time.time() - 100.0,
            _tool_start_time=now_mono - 12.0,
            _last_event_time=now_mono - 2.0,
            _get_tui_terminal_width=lambda: width,
        )
        frags = top_rule_fragments(cli_obj)
        plain = "".join(text for _, text in frags)
        expected_turn = format_duration_compact(100.0)
        assert cli_obj._status_bar_display_width(plain) <= width
        assert "↓ 547 tok" in plain
        assert expected_turn in plain
        assert f"12s / {expected_turn}" in plain

    def test_quiet_indicator_appears_after_15s_without_events(self):
        now_mono = time.monotonic()
        cli_obj = _make_cli(
            _spinner_text="Waiting for model",
            _prompt_start_time=time.time() - 30.0,
            _phase_start_time=now_mono - 18.0,
            _last_event_time=now_mono - 18.0,
            _get_tui_terminal_width=lambda: 120,
        )
        plain = "".join(text for _, text in top_rule_fragments(cli_obj))
        assert "quiet 18s" in plain

    def test_classic_spinner_falls_back_to_phase_start_time(self):
        cli_obj = _make_cli(
            _modern_layout=False,
            _spinner_text="Thinking...",
            _tool_start_time=0.0,
            _phase_start_time=time.monotonic() - 7.5,
        )
        rendered = cli_obj._render_spinner_text()
        assert "Thinking..." in rendered
        assert "s" in rendered
        assert "↓ 547 tok" in rendered

    def test_delegate_spinner_label_allows_56_char_goal(self):
        from agent.tool_executor import _delegate_spinner_label

        goal_56 = "A" * 56
        goal_80 = "B" * 80
        assert goal_56 in _delegate_spinner_label({"goal": goal_56})
        lbl_80 = _delegate_spinner_label({"goal": goal_80})
        assert ("B" * 56) in lbl_80
        assert ("B" * 57) not in lbl_80
