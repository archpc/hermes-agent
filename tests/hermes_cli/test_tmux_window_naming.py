"""Regression tests for contextual interactive tmux window naming."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import types
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from hermes_cli.tmux_window_naming import (
    MAX_WINDOW_NAME_LEN,
    OWNER_OPTION,
    TmuxWindowNamer,
    activate_tmux_window_naming,
    format_tmux_window_name,
    update_tmux_window_name,
)


class FakeTmux:
    """In-memory tmux state machine for deterministic unit tests."""

    def __init__(
        self,
        *,
        window_id: str = "@1",
        pane_id: str = "%1",
        panes: int = 1,
        window_name: str = "zsh",
        auto_rename: str = "1",
        window_options: dict[str, str] | None = None,
        pane_options: dict[str, str] | None = None,
    ) -> None:
        self.window_id = window_id
        self.pane_id = pane_id
        self.panes = panes
        self.window_name = window_name
        self.auto_rename = auto_rename
        self.window_options: dict[str, str] = dict(window_options or {})
        self.pane_options: dict[str, str] = dict(pane_options or {})
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        # argv[0] is tmux binary
        args = argv[1:]
        self.calls.append(args)
        cmd = args[0] if args else ""

        if cmd == "display-message":
            fmt = args[-1]
            if "#{window_id}" in fmt:
                out = f"{self.window_id}\t{self.panes}\t{self.window_name}\t{self.auto_rename}\n"
                return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        if cmd == "show-options":
            if "-wv" in args:
                opt = args[-1]
                if opt in self.window_options:
                    return subprocess.CompletedProcess(argv, 0, stdout=f"{self.window_options[opt]}\n", stderr="")
                return subprocess.CompletedProcess(argv, 1, stdout="", stderr=f"invalid option: {opt}")
            if "-w" in args:
                lines = [f"{k} {v}" for k, v in self.window_options.items()]
                return subprocess.CompletedProcess(argv, 0, stdout="\n".join(lines) + ("\n" if lines else ""), stderr="")
            if "-p" in args:
                lines = [f"{k} {v}" for k, v in self.pane_options.items()]
                return subprocess.CompletedProcess(argv, 0, stdout="\n".join(lines) + ("\n" if lines else ""), stderr="")

        if cmd == "set-option":
            if "-wu" in args:
                opt = args[-1]
                self.window_options.pop(opt, None)
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
            if "-w" in args:
                opt, val = args[-2], args[-1]
                if opt == "automatic-rename":
                    self.auto_rename = "1" if val in ("on", "1") else "0"
                else:
                    self.window_options[opt] = val
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        if cmd == "rename-window":
            self.window_name = args[-1]
            self.auto_rename = "0"  # tmux forces automatic-rename off on rename-window
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="unsupported")


@contextmanager
def _patched_tmux(fake: FakeTmux, *, tmux_env: dict[str, str] | None = None):
    env = {"TMUX": "/tmp/tmux-1000/default,123,0", "TMUX_PANE": fake.pane_id}
    if tmux_env is not None:
        env = tmux_env
    with (
        patch("hermes_cli.tmux_window_naming.shutil.which", return_value="/usr/bin/tmux"),
        patch("hermes_cli.tmux_window_naming.subprocess.run", side_effect=fake),
        patch.dict(os.environ, env, clear=False),
    ):
        yield


def test_format_tmux_window_name_sanitizes_and_caps():
    assert format_tmux_window_name("Fix auth bug", "/tmp/proj") == "hermes: Fix auth bug"
    assert format_tmux_window_name(None, "/tmp/my-repo") == "hermes: my-repo"
    assert format_tmux_window_name("", "/") == "hermes"

    dirty = "\x1b[31mFix\x1b[0m\n\tauth\x07\x1b]0;evil\x07  bug"
    assert format_tmux_window_name(dirty, "/tmp/proj") == "hermes: Fix auth bug"

    long_title = "Investigate very long authentication regression across gateway"
    formatted = format_tmux_window_name(long_title, "/tmp/proj")
    assert len(formatted) <= MAX_WINDOW_NAME_LEN
    assert formatted.startswith("hermes: ")
    assert formatted.endswith("…")


def test_non_tmux_and_unactivated_runs_are_noop():
    fake = FakeTmux()
    namer = TmuxWindowNamer()
    with (
        patch("hermes_cli.tmux_window_naming.shutil.which", return_value="/usr/bin/tmux"),
        patch("hermes_cli.tmux_window_naming.subprocess.run", side_effect=fake),
    ):
        assert namer.activate(title="Hello", cwd="/tmp/proj", environ={}) is False
        assert namer.activate(title="Hello", cwd="/tmp/proj", environ={"TMUX": "/tmp/s"}) is False
        assert namer.update(title="World", cwd="/tmp/proj") is False
        assert namer.restore() is False
    assert fake.calls == []


def test_lifecycle_preserves_and_restores_auto_rename_on():
    fake = FakeTmux(window_name="zsh", auto_rename="1")
    namer = TmuxWindowNamer()
    with _patched_tmux(fake):
        assert namer.activate(title=None, cwd="/tmp/hermes-agent") is True
        assert fake.window_name == "hermes: hermes-agent"
        assert fake.auto_rename == "0"
        assert fake.window_options[OWNER_OPTION] == f"{fake.pane_id}:{os.getpid()}"

        # Deduped when unchanged
        call_count = len(fake.calls)
        assert namer.update(title=None, cwd="/tmp/hermes-agent") is False
        assert len(fake.calls) == call_count

        # Title update
        assert namer.update(title="Debug OAuth", cwd="/tmp/hermes-agent") is True
        assert fake.window_name == "hermes: Debug OAuth"

        # Restore on exit: restores name THEN sets automatic-rename on
        assert namer.restore() is True
        assert fake.window_name == "zsh"
        assert fake.auto_rename == "1"
        assert OWNER_OPTION not in fake.window_options


def test_lifecycle_preserves_and_restores_auto_rename_off():
    fake = FakeTmux(window_name="Hermes", auto_rename="0")
    namer = TmuxWindowNamer()
    with _patched_tmux(fake):
        assert namer.activate(title="Sprint plan", cwd="/tmp/work") is True
        assert fake.window_name == "hermes: Sprint plan"
        assert namer.restore() is True
        assert fake.window_name == "Hermes"
        assert fake.auto_rename == "0"
        assert OWNER_OPTION not in fake.window_options


@pytest.mark.parametrize(
    "win_opts,pane_opts",
    [
        ({"@hx": "1"}, {}),
        ({"@hx_key": "abc"}, {}),
        ({"@hx_glyph": "●"}, {}),
        ({"@hx_role": "worker"}, {}),
        ({"@hx_owner": "coord"}, {}),
        ({}, {"@hx": "1"}),
        ({}, {"@hx_head": "worker"}),
    ],
)
def test_hermes_tmux_managed_window_is_completely_untouched(win_opts, pane_opts):
    fake = FakeTmux(
        window_name="agents",
        auto_rename="0",
        window_options=win_opts,
        pane_options=pane_opts,
    )
    namer = TmuxWindowNamer()
    with _patched_tmux(fake):
        assert namer.activate(title="My session", cwd="/tmp/repo") is False
        assert fake.window_name == "agents"
        assert OWNER_OPTION not in fake.window_options
        assert namer.restore() is False
        assert fake.window_name == "agents"


def test_shared_window_is_never_renamed_or_restored():
    fake = FakeTmux(window_name="dev", auto_rename="0", panes=2)
    namer = TmuxWindowNamer()
    with _patched_tmux(fake):
        assert namer.activate(title="Task", cwd="/tmp/repo") is False
        assert fake.window_name == "dev"
        assert OWNER_OPTION not in fake.window_options

    # Single pane on start, then user splits before exit -> restore must NOT overwrite
    fake2 = FakeTmux(window_name="dev", auto_rename="1", panes=1)
    namer2 = TmuxWindowNamer()
    with _patched_tmux(fake2):
        assert namer2.activate(title="Task", cwd="/tmp/repo") is True
        assert fake2.window_name == "hermes: Task"
        fake2.panes = 2
        assert namer2.update(title="Updated", cwd="/tmp/repo") is False
        assert fake2.window_name == "hermes: Task"
        assert namer2.restore() is False
        assert fake2.window_name == "hermes: Task"
        assert OWNER_OPTION not in fake2.window_options


def test_manual_user_rename_stops_updates_and_is_preserved_on_exit():
    fake = FakeTmux(window_name="zsh", auto_rename="1")
    namer = TmuxWindowNamer()
    with _patched_tmux(fake):
        assert namer.activate(title="Initial", cwd="/tmp/repo") is True
        assert fake.window_name == "hermes: Initial"

        # User manually renames the tmux window
        fake.window_name = "my-custom-tab"

        # Subsequent title updates must stop
        assert namer.update(title="New Auto Title", cwd="/tmp/repo") is False
        assert fake.window_name == "my-custom-tab"

        # Exit restore must preserve user's manual name and still clean up owner option
        assert namer.restore() is False
        assert fake.window_name == "my-custom-tab"
        assert OWNER_OPTION not in fake.window_options


def test_concurrent_live_owner_blocks_and_stale_dead_owner_is_reclaimed():
    # Live foreign PID owns window -> no-op
    fake_live = FakeTmux(
        window_name="hermes: Other",
        auto_rename="0",
        window_options={OWNER_OPTION: "%99:424242"},
    )
    namer_live = TmuxWindowNamer()
    with _patched_tmux(fake_live), patch("hermes_cli.tmux_window_naming._is_pid_alive", return_value=True):
        assert namer_live.activate(title="Mine", cwd="/tmp/repo") is False
        assert fake_live.window_name == "hermes: Other"
        assert fake_live.window_options[OWNER_OPTION] == "%99:424242"

    # Dead PID (crashed previous Hermes) -> stale owner is reclaimed cleanly
    fake_stale = FakeTmux(
        window_name="hermes: Crashed",
        auto_rename="0",
        window_options={OWNER_OPTION: "%99:999999"},
    )
    namer_stale = TmuxWindowNamer()
    with _patched_tmux(fake_stale), patch("hermes_cli.tmux_window_naming._is_pid_alive", return_value=False):
        assert namer_stale.activate(title="Recovered", cwd="/tmp/repo") is True
        assert fake_stale.window_name == "hermes: Recovered"
        assert fake_stale.window_options[OWNER_OPTION] == f"{fake_stale.pane_id}:{os.getpid()}"
        assert namer_stale.restore() is True
        assert fake_stale.window_name == "hermes: Crashed"
        assert OWNER_OPTION not in fake_stale.window_options


def test_cli_mixins_wire_tmux_updates_on_new_resume_title_and_status_bar(tmp_path):
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    from hermes_cli.cli_loops_mixin import CLILoopsMixin
    from hermes_cli.cli_session_mixin import CLISessionMixin
    from hermes_cli.cli_status_bar_mixin import CLIStatusBarMixin

    calls: list[tuple[str | None, bool]] = []

    class DummyCLI(CLISessionMixin):
        def __init__(self):
            self.session_id = "s1"
            self.session_start = None
            self.conversation_history = []
            self._pending_title = None
            self._resumed = False
            self._session_db = None
            self.agent = None
            self.model = "m"
            self.provider = "p"
            self.reasoning_config = None
            self.max_turns = 10
            self.service_tier = None
            self._status_bar_title_checked_at = 0.0
            self._status_bar_title_session_id = None
            self._status_bar_title_cache = ""

        def _sync_tmux_window_name(self, title=None, *, async_update=False):
            calls.append((title, async_update))

    cli = DummyCLI()
    # Status bar polling triggers async tmux update when title changes
    cli._session_db = types.SimpleNamespace(
        get_session_title=lambda _sid: "Auto Generated Title",
        get_compression_tip=lambda sid: sid,
    )
    got = CLIStatusBarMixin._get_status_bar_session_title(cli)
    assert got == "Auto Generated Title"
    assert calls[-1] == ("Auto Generated Title", True)

    # /title command triggers immediate sync
    import sys
    from datetime import datetime
    fake_cli_mod = types.SimpleNamespace(
        _cprint=lambda *_a, **_k: None,
        _sync_process_session_id=lambda _sid: None,
        CLI_CONFIG={"agent": {}, "model": {}},
        _parse_service_tier_config=lambda _v: None,
        _split_model_config_default=lambda m: (m, ""),
        datetime=datetime,
        logger=types.SimpleNamespace(debug=lambda *_a, **_k: None),
    )
    cli._session_db.get_session = lambda _sid: {"id": "s1"}
    cli._session_db.set_session_title = lambda _sid, _t: True
    with patch.dict(sys.modules, {"cli": fake_cli_mod}):
        CLILoopsMixin._cmd_title(cli, "/title Custom Tab")
        assert calls[-1] == ("Custom Tab", False)

        # /new command triggers sync (untitled -> None, titled -> title)
        cli._session_db.end_session = lambda *_a, **_k: None
        cli._session_db.delete_session_if_empty = lambda *_a, **_k: False
        cli._session_db.create_session = lambda **_k: None
        with (
            patch("hermes_cli.cli_model_switch_mixin._resolve_cli_reasoning"),
            patch("hermes_cli.cli_config_load.refresh_cli_config_if_changed"),
        ):
            CLISessionMixin.new_session(cli, silent=True, title=None)
            assert calls[-1] == (None, False)

        # /resume triggers sync with resumed session's title
        cli._session_db.get_resume_conversations = lambda _rid: ([], [])
        cli._session_db.reopen_session = lambda _tid: None
        cli._resolve_resume_target = lambda _t: ("s2", {"id": "s2", "title": "Resumed Work"})
        cli._display_resumed_history = lambda: None
        cli._restore_session_cwd = lambda _m: None
        cli._restore_session_yolo = lambda _m: None
        cli._restore_session_model = lambda _m: None
        with (
            patch("hermes_cli.cli_commands_mixin._cp"),
            patch("hermes_cli.cli_commands_mixin._gateway_open", return_value=("s2", None)),
            patch("hermes_cli.cli_commands_mixin._end_current_session"),
            patch("hermes_cli.cli_commands_mixin._sync_agent_to_session"),
            patch("hermes_cli.kanban_resume_guard.kanban_resume_refusal", return_value=None),
        ):
            CLICommandsMixin._handle_resume_command(cli, "/resume s2")
            assert calls[-1] == ("Resumed Work", False)


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux binary not installed")
def test_disposable_socket_tmux_real_lifecycle(tmp_path):
    sock = f"hermes-test-{os.getpid()}-{int(time.time() * 1000)}"
    tmux_bin = shutil.which("tmux")
    assert tmux_bin is not None

    def _tmux(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [tmux_bin, "-L", sock, "-f", "/dev/null", *args],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )

    try:
        res = _tmux("new-session", "-d", "-s", "hermes-test", "-c", str(tmp_path))
        assert res.returncode == 0, res.stderr
        pane_id = _tmux("display-message", "-p", "-t", "hermes-test:0.0", "#{pane_id}").stdout.strip()
        assert pane_id.startswith("%")

        orig_name = _tmux("display-message", "-p", "-t", pane_id, "#{window_name}").stdout.strip()
        orig_auto = _tmux("display-message", "-p", "-t", pane_id, "#{automatic-rename}").stdout.strip()
        assert orig_auto == "1"

        namer = TmuxWindowNamer()
        # Route namer's tmux calls to the disposable socket so we never touch any live tmux server.

        def _socket_run(*args: str, timeout: float = 0.5):
            proc = subprocess.run(
                [tmux_bin, "-L", sock, *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return proc.returncode, (proc.stdout or "").rstrip("\n")

        namer._run_tmux = _socket_run  # type: ignore[method-assign]
        with namer._lock:
            namer._active = True
            namer._pane_id = pane_id
            namer._pid = os.getpid()
            namer._owner_token = f"{pane_id}:{os.getpid()}"
            namer._tmux_bin = tmux_bin

        assert namer.update(title=None, cwd=str(tmp_path), force=True) is True
        cur_name = _tmux("display-message", "-p", "-t", pane_id, "#{window_name}").stdout.strip()
        assert cur_name == format_tmux_window_name(None, str(tmp_path))

        assert namer.update(title="Fix Socket Test", cwd=str(tmp_path)) is True
        cur_name = _tmux("display-message", "-p", "-t", pane_id, "#{window_name}").stdout.strip()
        assert cur_name == "hermes: Fix Socket Test"

        assert namer.restore() is True
        restored_name = _tmux("display-message", "-p", "-t", pane_id, "#{window_name}").stdout.strip()
        restored_auto = _tmux("display-message", "-p", "-t", pane_id, "#{automatic-rename}").stdout.strip()
        owner_after = _tmux("show-options", "-wv", "-t", pane_id, OWNER_OPTION)
        assert restored_name == orig_name
        assert restored_auto == "1"
        assert owner_after.returncode != 0
    finally:
        _tmux("kill-server")


@pytest.mark.parametrize("reason", ["hx_managed", "shared_window", "foreign_owner"])
def test_early_bailout_does_not_churn_threads_or_subprocesses(reason):
    if reason == "hx_managed":
        fake = FakeTmux(window_name="agents", auto_rename="0", window_options={"@hx": "1"})
    elif reason == "shared_window":
        fake = FakeTmux(window_name="dev", auto_rename="0", panes=2)
    else:
        fake = FakeTmux(
            window_name="hermes: Other",
            auto_rename="0",
            window_options={OWNER_OPTION: "%99:424242"},
        )

    namer = TmuxWindowNamer()
    spawned_threads: list[threading.Thread] = []
    real_thread = threading.Thread

    def _spy_thread(*args, **kwargs):
        t = real_thread(*args, **kwargs)
        spawned_threads.append(t)
        return t

    with (
        _patched_tmux(fake),
        patch("hermes_cli.tmux_window_naming._NAMER", namer),
        patch("hermes_cli.tmux_window_naming._is_pid_alive", return_value=True),
        patch("hermes_cli.tmux_window_naming.threading.Thread", side_effect=_spy_thread),
    ):
        assert activate_tmux_window_naming(title="Init", cwd="/tmp/repo") is False
        calls_after_activate = len(fake.calls)

        # Repeated status-bar async polls with the same (title, cwd) must not spawn threads or tmux calls.
        for _ in range(5):
            assert update_tmux_window_name(title="Init", cwd="/tmp/repo", async_update=True) is False
        assert spawned_threads == []
        assert len(fake.calls) == calls_after_activate

        if reason == "hx_managed":
            # @hx-managed window latches inactive permanently, even if title changes.
            assert namer.is_active is False
            assert update_tmux_window_name(title="Changed", cwd="/tmp/repo", async_update=True) is False
            assert spawned_threads == []
            assert len(fake.calls) == calls_after_activate
        else:
            # Shared window or foreign owner still re-checks if title changes (e.g. /title, /new, /resume).
            if reason == "shared_window":
                fake.panes = 1
            else:
                fake.window_options.pop(OWNER_OPTION, None)
            assert update_tmux_window_name(title="Changed", cwd="/tmp/repo", async_update=False) is True
            assert fake.window_name == "hermes: Changed"


def test_concurrent_async_updates_for_same_key_spawn_at_most_one_thread():
    fake = FakeTmux(window_name="zsh", auto_rename="1")
    namer = TmuxWindowNamer()

    started = threading.Event()
    release = threading.Event()
    block_next_rename = False

    def _blocking_tmux(argv: list[str], **kwargs):
        if block_next_rename and len(argv) > 1 and argv[1] == "rename-window":
            started.set()
            assert release.wait(timeout=5.0), "timed out waiting to release tmux subprocess"
        return fake(argv, **kwargs)

    spawned_threads: list[threading.Thread] = []
    real_thread = threading.Thread

    def _spy_thread(*args, **kwargs):
        t = real_thread(*args, **kwargs)
        spawned_threads.append(t)
        return t

    with (
        patch("hermes_cli.tmux_window_naming.shutil.which", return_value="/usr/bin/tmux"),
        patch("hermes_cli.tmux_window_naming.subprocess.run", side_effect=_blocking_tmux),
        patch.dict(os.environ, {"TMUX": "/tmp/tmux-1000/default,123,0", "TMUX_PANE": fake.pane_id}, clear=False),
        patch("hermes_cli.tmux_window_naming._NAMER", namer),
        patch("hermes_cli.tmux_window_naming.threading.Thread", side_effect=_spy_thread),
    ):
        assert activate_tmux_window_naming(title="Start", cwd="/tmp/repo") is True
        assert fake.window_name == "hermes: Start"

        block_next_rename = True
        assert update_tmux_window_name(title="InFlight", cwd="/tmp/repo", async_update=True) is True
        assert started.wait(timeout=2.0), "background thread did not reach tmux subprocess"

        # Repeated repaints while subprocess is in flight must not block or spawn duplicate threads.
        for _ in range(10):
            assert update_tmux_window_name(title="InFlight", cwd="/tmp/repo", async_update=True) is False
        assert len(spawned_threads) == 1

        release.set()
        spawned_threads[0].join(timeout=2.0)
        assert not spawned_threads[0].is_alive()
        assert fake.window_name == "hermes: InFlight"
        assert namer._inflight_key is None

        # Subsequent update with a new title works cleanly after inflight clears.
        block_next_rename = False
        assert update_tmux_window_name(title="Next", cwd="/tmp/repo", async_update=True) is True
        assert len(spawned_threads) == 2
        spawned_threads[1].join(timeout=2.0)
        assert fake.window_name == "hermes: Next"
