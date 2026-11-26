"""display.bell_on_prompt / bell_on_complete also drive OSC 9 + Warp OSC 777 via _ring_bell."""

import json
import queue
from unittest.mock import MagicMock

import pytest

from cli import HermesCLI
from hermes_cli import terminal_notify

_WARP_OK = {
    "TERM_PROGRAM": "WarpTerminal",
    "WARP_CLI_AGENT_PROTOCOL_VERSION": "1",
    "WARP_CLIENT_VERSION": "v0.2026.08.01.00.00.stable_01",
}


def _ring(monkeypatch, *, flag_on, env, **kwargs):
    for key in (*_WARP_OK, "TMUX"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    written = []
    monkeypatch.setattr(terminal_notify, "write_tty", written.append)
    cli = HermesCLI.__new__(HermesCLI)
    cli.bell_on_prompt = flag_on
    cli.session_id = "sess-1"
    cli._ring_bell(prompt=True, **kwargs)
    return "".join(written)


def test_osc9_body_emitted_and_sanitized_only_when_flag_on(monkeypatch):
    out = _ring(monkeypatch, flag_on=True, env={}, context="approval\x1b\x07\x00\x7f!")
    assert out == "\a\x1b]9;Hermes: approval!\x07"
    assert _ring(monkeypatch, flag_on=False, env={}, context="approval") == ""


def test_warp_osc777_only_under_supported_warp_build(monkeypatch):
    out = _ring(monkeypatch, flag_on=True, env=_WARP_OK, context="approval", detail="rm -rf build")
    prefix = "\x1b]777;notify;warp://cli-agent;"
    assert out.count(prefix) == 1
    payload = json.loads(out.split(prefix, 1)[1].rstrip("\x07"))
    assert payload["agent"] == "hermes"
    assert payload["event"] == "permission_request"
    assert payload["summary"] == "rm -rf build"
    assert payload["session_id"] == "sess-1"
    assert payload["v"] == 1
    # Broken build (advertises the protocol var but can't render) → OSC 9 only.
    broken = dict(_WARP_OK, WARP_CLIENT_VERSION="v0.2026.03.25.08.24.stable_05")
    assert prefix not in _ring(monkeypatch, flag_on=True, env=broken, context="approval")
    # Not Warp at all → OSC 9 only.
    not_warp = dict(_WARP_OK, TERM_PROGRAM="ghostty")
    assert prefix not in _ring(monkeypatch, flag_on=True, env=not_warp, context="approval")


def test_running_app_gets_bell_and_osc9_on_its_loop_never_a_second_tty_writer(monkeypatch):
    """With the prompt_toolkit app live, the bell + notification must reach the tty through the
    app's output ON THE APP LOOP, never via a second writer from the calling thread."""
    for key in (*_WARP_OK, "TMUX"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(terminal_notify, "write_tty", lambda seq: pytest.fail(f"stray tty write: {seq!r}"))

    class _Output:
        raw = []

        def write_raw(self, data):
            self.raw.append(data)

        def flush(self):
            self.raw.append("<flush>")

    class _Loop:
        queued = []

        def call_soon_threadsafe(self, fn):
            self.queued.append(fn)

    class _App:
        _is_running = True
        loop = _Loop()
        output = _Output()

    cli = HermesCLI.__new__(HermesCLI)
    cli.bell_on_complete = True
    cli.session_id = "sess-1"
    cli._app = _App()
    cli._ring_bell(context="turn complete")
    # Nothing touched the tty from the calling thread; the write is queued for the loop.
    assert _Output.raw == []
    assert len(_Loop.queued) == 1
    _Loop.queued[0]()
    assert _Output.raw == ["\a\x1b]9;Hermes: turn complete\x07", "<flush>"]


def test_tmux_passthrough_wraps_osc9_and_keeps_raw_bell_outside(monkeypatch):
    """Inside tmux, OSC 9 is wrapped in DCS passthrough while raw BEL stays outside for tmux bell-action."""
    out_tmux = _ring(
        monkeypatch,
        flag_on=True,
        env={"TMUX": "/tmp/tmux-1000/default,123,0"},
        context="approval",
    )
    assert out_tmux == "\a\x1bPtmux;\x1b\x1b]9;Hermes: approval\x07\x1b\\"
    assert out_tmux.startswith("\a\x1bPtmux;")
    assert out_tmux.endswith("\x1b\\")
    assert out_tmux.count("\x1bPtmux;") == 1

    # Outside tmux (unset or empty TMUX), emit raw BEL + raw OSC 9.
    assert _ring(monkeypatch, flag_on=True, env={}, context="approval") == "\a\x1b]9;Hermes: approval\x07"
    assert _ring(monkeypatch, flag_on=True, env={"TMUX": ""}, context="approval") == "\a\x1b]9;Hermes: approval\x07"


def test_tmux_passthrough_wraps_osc9_and_warp_osc777_together_on_running_app(monkeypatch):
    """Inside tmux + supported Warp build, both OSC 9 and OSC 777 are wrapped together with raw BEL outside."""
    for key, value in _WARP_OK.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TMUX", "/tmp/tmux-1000/default,123,0")
    monkeypatch.setattr(terminal_notify, "write_tty", lambda seq: pytest.fail(f"stray tty write: {seq!r}"))

    class _Output:
        raw = []

        def write_raw(self, data):
            self.raw.append(data)

        def flush(self):
            self.raw.append("<flush>")

    class _Loop:
        queued = []

        def call_soon_threadsafe(self, fn):
            self.queued.append(fn)

    class _App:
        _is_running = True
        loop = _Loop()
        output = _Output()

    cli = HermesCLI.__new__(HermesCLI)
    cli.bell_on_prompt = True
    cli.session_id = "sess-1"
    cli._app = _App()
    cli._ring_bell(prompt=True, context="approval", detail="rm -rf build")
    assert len(_Loop.queued) == 1
    _Loop.queued[0]()
    assert len(_Output.raw) == 2
    assert _Output.raw[1] == "<flush>"
    emitted = _Output.raw[0]
    assert emitted.startswith("\a\x1bPtmux;\x1b\x1b]9;Hermes: approval\x07\x1b\x1b]777;notify;warp://cli-agent;")
    assert emitted.endswith("\x07\x1b\\")
    assert emitted.count("\x1bPtmux;") == 1


def test_no_duplicate_notifications_on_turn_complete_or_blocking_prompt(monkeypatch):
    """Single turn completion and blocking prompt each emit exactly one notification."""
    monkeypatch.delenv("TMUX", raising=False)
    for key in _WARP_OK:
        monkeypatch.delenv(key, raising=False)
    written = []
    monkeypatch.setattr(terminal_notify, "write_tty", written.append)

    # 1) Turn completion via _chat_render_turn
    cli = HermesCLI.__new__(HermesCLI)
    cli.bell_on_complete = True
    cli.bell_on_prompt = True
    cli.session_id = "sess-1"
    cli._app = None
    cli._interrupt_queue = queue.Queue()
    cli._pending_input = queue.Queue()
    cli._voice_tts = None
    cli._voice_continuous = False
    cli.agent = MagicMock(max_iterations=500)
    cli._chat_print_reasoning_box = lambda turn: None
    cli._chat_print_response_panel = lambda turn, response: None
    cli._emit_focus_recovery_line = lambda: None

    turn = MagicMock()
    turn.mute_notification_reply = False
    turn.result = {"completed": True, "final_response": "done"}
    turn.use_streaming_tts = False
    cli._chat_render_turn(turn, MagicMock(), None)
    assert len(written) == 1
    assert written[0].startswith("\a\x1b]9;Hermes: ")

    # 2) Blocking prompt via _clarify_callback
    written.clear()
    cli._paint_now = lambda: None
    cli._clarify_state = None
    cli._clarify_freetext = False
    cli._clarify_deadline = None
    cli._clarify_multi_base = None
    monkeypatch.setattr(cli, "_poll_modal_queue", lambda q, attr: {"q1": "yes"})
    cli._clarify_callback([{"qid": "q1", "question": "Proceed?", "choices": ["yes", "no"], "multi_select": False}])
    assert len(written) == 1
    assert written[0].startswith("\a\x1b]9;Hermes: ")
