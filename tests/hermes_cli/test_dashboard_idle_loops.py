"""The dashboard's client-scoped idle loops (report 07, R3 + R6).

With zero WebSocket clients and no request inside the grace window, the 60 s authenticated
self-test and the 2 s loop heartbeat are pure idle work: one authed HTTP + ``state.db`` round
trip a minute and 0.5 Hz wakeups for a dashboard nobody is looking at (28.6 h of it on the
host audited in report 07). Both must park with zero probes, report an honest ``unknown``
self-test rather than a stale verdict, and resume on the first real request or WS accept.
"""

from __future__ import annotations

import asyncio
import contextlib

import pytest


def _ws():
    from hermes_cli import web_server

    return web_server


class _FakeLoop:
    """Stand-in for the serving loop: records ``call_later`` and runs ticks on demand."""

    def __init__(self) -> None:
        self.t = 0.0
        self.pending: list[tuple[float, object, tuple]] = []

    def time(self) -> float:
        return self.t

    def call_later(self, delay, callback, *args):
        self.pending.append((delay, callback, args))

    def tick(self, advance: float = 2.0) -> None:
        """Fire the single armed tick (asserts exactly one is armed)."""
        assert len(self.pending) == 1, f"expected one armed timer, got {len(self.pending)}"
        self.t += advance
        _delay, callback, args = self.pending.pop()
        callback(*args)


# ── the gate itself ──────────────────────────────────────────────────────────


def test_gate_is_inactive_once_the_grace_window_lapses():
    clock = {"t": 0.0}
    gate = _ws().DashboardActivityGate(grace_seconds=300.0, now=lambda: clock["t"])
    clock["t"] = 299.0
    assert gate.active() is True  # boot counts as recent activity
    clock["t"] = 301.0
    assert gate.active() is False

    gate.note_request()
    assert gate.active() is True
    gate.client_connected()
    clock["t"] = 10_000.0
    assert gate.active() is True  # a live client keeps it active regardless of the clock
    gate.client_disconnected()
    assert gate.active() is True  # the disconnect itself is fresh activity…
    clock["t"] = 10_000.0 + 301.0
    assert gate.active() is False  # …and the grace window then lapses


def test_gate_wakes_a_waiter_on_the_first_request():
    clock = {"t": 0.0}
    gate = _ws().DashboardActivityGate(grace_seconds=300.0, now=lambda: clock["t"])
    clock["t"] = 1_000.0  # constructed (booted) long ago, nobody since
    assert gate.active() is False

    async def _main() -> bool:
        task = asyncio.create_task(gate.wait_until_active())
        await asyncio.sleep(0)
        assert not task.done(), "gate returned while nobody was attached"
        gate.note_request()  # an HTTP request lands
        await asyncio.wait_for(task, timeout=1.0)
        return True

    assert asyncio.run(_main()) is True


# ── self-test loop ───────────────────────────────────────────────────────────


def test_selftest_makes_zero_probes_with_no_clients_and_reports_unknown(monkeypatch):
    ws = _ws()
    clock = {"t": 0.0}
    gate = ws.DashboardActivityGate(grace_seconds=300.0, now=lambda: clock["t"])
    clock["t"] = 1_000.0  # booted long ago, nobody attached since
    probes: list[int] = []

    async def _probe() -> None:
        probes.append(1)

    health = ws.DashboardHealth()
    monkeypatch.setattr(ws, "DASHBOARD_HEALTH", health)
    monkeypatch.setattr(ws, "_dashboard_selftest_once", _probe)
    monkeypatch.setattr(ws, "_DASHBOARD_SELFTEST_INTERVAL_SECONDS", 0.0)

    async def _main() -> None:
        task = asyncio.create_task(ws._dashboard_selftest_loop(gate))
        for _ in range(30):
            await asyncio.sleep(0)
        assert probes == [], "self-test probed an unvisited dashboard"
        assert health.selftest_status == "unknown"
        # A previous verdict must not survive as a stale answer.
        health.record_selftest(False, 500)
        assert health.snapshot()["status"] == "degraded"
        health.mark_selftest_dormant()
        assert health.snapshot()["selftest"] == "unknown"
        assert health.snapshot()["status"] == "ok"

        gate.note_request()  # a client shows up
        for _ in range(50):
            await asyncio.sleep(0)
            if probes:
                break
        assert probes, "self-test never resumed after client activity"

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    asyncio.run(_main())


def test_selftest_keeps_its_cadence_while_a_client_is_attached(monkeypatch):
    ws = _ws()
    gate = ws.DashboardActivityGate(grace_seconds=300.0, now=lambda: 0.0)
    gate.client_connected()  # Desktop / browser tab holding a WS
    probes: list[int] = []

    async def _probe() -> None:
        probes.append(1)

    monkeypatch.setattr(ws, "DASHBOARD_HEALTH", ws.DashboardHealth())
    monkeypatch.setattr(ws, "_dashboard_selftest_once", _probe)
    monkeypatch.setattr(ws, "_DASHBOARD_SELFTEST_INTERVAL_SECONDS", 0.0)

    async def _main() -> None:
        task = asyncio.create_task(ws._dashboard_selftest_loop(gate))
        for _ in range(50):
            await asyncio.sleep(0)
            if len(probes) >= 2:
                break
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    asyncio.run(_main())
    assert len(probes) >= 2, "an attached client must keep the self-test running"


# ── loop heartbeat ──────────────────────────────────────────────────────────


def test_heartbeat_parks_with_no_clients_and_rearms_on_activity(monkeypatch):
    ws = _ws()
    loop = _FakeLoop()
    gate = ws.DashboardActivityGate(grace_seconds=300.0, now=loop.time)

    ws._start_loop_heartbeat(loop, gate=gate)
    assert len(loop.pending) == 1  # armed at boot

    loop.t = 600.0  # nothing served for ten minutes → gate inactive
    loop.tick()
    assert loop.pending == [], "heartbeat re-armed with nobody attached (0.5 Hz idle wake)"

    gate.note_request()  # first HTTP request / WS accept
    assert len(loop.pending) == 1, "heartbeat did not resume on client activity"

    loop.tick()
    assert len(loop.pending) == 1, "heartbeat stopped while a client was active"


def test_heartbeat_still_warns_on_a_stall(monkeypatch):
    ws = _ws()
    loop = _FakeLoop()
    warnings: list[str] = []
    monkeypatch.setattr(ws._log, "warning", lambda msg, *a, **k: warnings.append(msg % a if a else msg))
    ws._start_loop_heartbeat(loop)  # no gate: behaves exactly as before this change

    loop.tick(advance=30.0)  # a 28 s late tick = a GIL stall
    assert any("stalled" in message for message in warnings)
    assert len(loop.pending) == 1  # always re-arms without a gate


def test_heartbeat_is_armed_for_the_running_loop_at_startup():
    """`_on_server_started` arms the same helper (no inline chain left behind)."""
    import inspect

    source = inspect.getsource(_ws()._on_server_started)
    assert "_start_loop_heartbeat(" in source
    assert "call_later(_hb_interval" not in source


def test_ws_tracking_counts_clients_on_the_gate():
    """The ASGI wrapper feeds the gate: an accept bumps the live count, the close releases it."""
    ws = _ws()

    async def _main() -> None:
        gate = ws.DashboardActivityGate(now=lambda: 0.0)
        seen: dict[str, int] = {}

        async def _app(scope, receive, send):
            if scope["type"] == "websocket":
                await send({"type": "websocket.accept"})
                seen["live"] = gate.live_count()

        wrapped = __import__(
            "hermes_cli.web_server_idle_exit", fromlist=["wrap_asgi_with_ws_tracking"]
        ).wrap_asgi_with_ws_tracking(_app, gate)

        async def _send(message):
            return None

        await wrapped({"type": "websocket"}, None, _send)
        assert seen["live"] == 1, "an accepted WS did not count as a live client"
        assert gate.live_count() == 0, "the closed scope never released its client"

    asyncio.run(_main())
