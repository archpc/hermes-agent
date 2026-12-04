"""Offline tests for MCP stdio metadata, fatal init detection, circuit breaker, and outcome_uncertain."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from hermes_cli import process_identity as pi
from tools.mcp.handlers import _handle_fatal_init_failure
from tools.mcp.health import MCPServerHealthMixin, is_fatal_init_error
from tools.mcp.server_run import MCPServerRunMixin, _RetryBudget
from tools.mcp.transport import MCPServerTransportMixin, _resolve_stdio_release


class _FakeStdioTask(MCPServerRunMixin, MCPServerTransportMixin, MCPServerHealthMixin):
    def __init__(self, name: str, config: dict | None = None):
        self.name = name
        self._config = config or {"command": sys.executable, "args": ["-c", "pass"]}
        self.session = None
        self._ready = asyncio.Event()
        self._shutdown_event = asyncio.Event()
        self._reconnect_event = asyncio.Event()
        self._tools = []
        self._registered_tool_names = []
        self._error = None
        self._reconnect_retries = 0
        self._session_proven = False
        self._ever_connected = True
        self._was_parked = False
        self._park_reason = None
        self._last_park_line = None
        self._parked_probe_failures = 0
        self._park_quiet = False
        self._inflight_tasks = set()
        self._reconnecting = False
        self._suspect_reason = None
        self._teardown_race = False
        self._permanent_grace_used = False
        self._stdio_child_pids = set()
        self._auth_type = ""
        self._single_instance = bool(self._config.get("single_instance"))
        self._rpc_lock = asyncio.Lock()
        self._refresh_lock = asyncio.Lock()
        self._pending_refresh_tasks = set()
        self._lifecycle_started_at = 0.0
        self._last_tool_call_at = 0.0
        self._idle_timeout_seconds = None
        self._max_lifetime_seconds = None
        self._recycled_reason = None
        self._health = "healthy"
        self._failed_init_reason = None
        self._circuit_state = "closed"
        self._restart_budget_remaining = 2
        self._restart_history = []
        self._outcome_uncertain = False
        self._stdio_resolved_release = ""


def _spawn_sleeper() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_track_spawned_children_records_release_and_ownership(monkeypatch, tmp_path):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    script = tmp_path / "srv.py"
    script.write_text("# dummy", encoding="utf-8")
    proc = _spawn_sleeper()
    try:
        task = _FakeStdioTask("rea", {"command": sys.executable, "args": [str(script)], "single_instance": True})
        task._stdio_resolved_release = _resolve_stdio_release(sys.executable, [str(script)])
        task._track_spawned_children({proc.pid})

        entries = pi.ledger_entries(all_installs=True)
        match = [e for e in entries if e.get("pid") == proc.pid]
        assert len(match) == 1
        e = match[0]
        assert e["subsystem"] == "mcp"
        assert e["ownership_mode"] == "exclusive"
        assert e["lifecycle_policy"] == "session-scoped"
        assert e["worker_id"] == "rea"
        assert e["resolved_release"] == os.path.realpath(str(script))
        assert e["pgid"] is not None
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


def test_fatal_init_detection_terminates_wedged_child_and_preserves_outcome_uncertain(monkeypatch, tmp_path):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    proc = _spawn_sleeper()
    try:
        task = _FakeStdioTask("rea")
        task._stdio_resolved_release = str(tmp_path / "bin" / "rea")
        task._track_spawned_children({proc.pid})
        task._stdio_child_pids = {proc.pid}

        monkeypatch.setattr("tools.mcp.handlers._lookup_reconnectable_server", lambda name: task)
        monkeypatch.setattr("tools.mcp.handlers._mcp_loop_running", lambda: False)
        monkeypatch.setattr("tools.mcp.handlers._strike", lambda name, msg, outcome_uncertain=False: json.dumps({
            "error": msg, "outcome_uncertain": outcome_uncertain,
        }))

        replayed = []
        res = json.loads(_handle_fatal_init_failure(
            "rea",
            RuntimeError("Do not repeat this startup: could not start backend"),
            lambda: replayed.append(True),
            "call_tool",
            call_may_have_side_effects=True,
        ))
        assert replayed == []  # never auto-replayed
        assert res["outcome_uncertain"] is True
        assert task._health == "failed_init"
        assert task._reconnect_event.is_set() is True
        proc.wait(timeout=5)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_missing_resolved_release_and_circuit_breaker_opens(monkeypatch, tmp_path):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    assert is_fatal_init_error(RuntimeError("Do not repeat this startup")) is True
    assert is_fatal_init_error(RuntimeError("could not start service")) is True
    assert is_fatal_init_error(RuntimeError("transient timeout")) is False

    task = _FakeStdioTask("rea")
    task._stdio_resolved_release = str(tmp_path / "deleted_release" / "server.py")
    assert task._stdio_release_dir_missing() is True
    task._restart_budget_remaining = 1

    parked_calls = []

    async def fake_park(reason, quiet=False):
        parked_calls.append((reason, quiet))
        return True  # simulate shutdown after parking

    monkeypatch.setattr(task, "_park", fake_park)

    async def _run():
        budget = _RetryBudget()
        cont = await task._on_transport_error(RuntimeError("could not start"), budget)
        assert cont is False
        assert task._circuit_state == "open"
        assert task._health == "circuit_open"
        assert task._restart_budget_remaining == 0
        assert parked_calls == [("after failed_init circuit open", True)]

    asyncio.run(_run())


def test_is_error_json_payload_triggers_controlled_recovery(monkeypatch, tmp_path):
    from tools.mcp.handlers import _record_call_outcome
    from tools.registry import tool_error

    proc = _spawn_sleeper()
    try:
        task = _FakeStdioTask("rea")
        task._stdio_resolved_release = str(tmp_path / "bin" / "rea")
        task._track_spawned_children({proc.pid})
        task._stdio_child_pids = {proc.pid}
        monkeypatch.setattr("tools.mcp.handlers._lookup_reconnectable_server", lambda name: task)
        monkeypatch.setattr("tools.mcp.handlers._mcp_loop_running", lambda: False)

        payload = tool_error("Do not repeat this startup. Tell the user REA could not start.")
        res = json.loads(_record_call_outcome("rea", payload, call_may_have_side_effects=True))
        assert res["outcome_uncertain"] is True
        assert task._health == "failed_init"
        assert task._reconnect_event.is_set() is True
        proc.wait(timeout=5)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
