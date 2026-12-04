"""Zero-peer idle parking for the tui_gateway watcher threads (ADR-001).

With no client attached a broadcast has nowhere to go: ``hermes-change-watcher`` and
``hermes-lease-watcher`` must block on a ``threading.Event`` (0 wakeups/s) instead of polling every
500 ms, and resume the moment a peer registers (``register_live_transport``) or local state moves.
With a peer attached both keep their 0.5 s cadence, so live UI updates are unchanged.
"""

from __future__ import annotations

import threading
import time
import types

import pytest

from tui_gateway import server

_REAL_THREAD = threading.Thread


def _captured_loop(monkeypatch, starter) -> tuple:
    """Run *starter* with ``threading.Thread`` stubbed so its loop target can be driven by the test."""
    captured: list = []

    class _Thread:
        def __init__(self, target, **_kwargs):
            captured.append(target)

        def start(self):
            return None

    monkeypatch.setattr(server.threading, "Thread", _Thread)
    starter()
    assert captured, "no watcher loop was created"
    return captured[0], _Thread


@pytest.fixture()
def fresh_watchers(monkeypatch, tmp_path):
    """Fresh wake/stop events and no attached peer for both watcher threads."""
    from tui_gateway import change_watcher, methods_display_watch

    change_wake = threading.Event()
    change_stop = threading.Event()
    lease_wake = threading.Event()
    lease_stop = threading.Event()
    lease_started = threading.Event()

    monkeypatch.setattr(server, "_hermes_home", str(tmp_path))
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(server, "_live_transports", set())
    monkeypatch.setattr(server, "_stdio_is_rpc_channel", False)
    monkeypatch.setattr(server, "_change_wake", change_wake)
    monkeypatch.setattr(server, "_change_watcher_stop", change_stop)
    monkeypatch.setattr(server, "_lease_watcher_wake", lease_wake)
    monkeypatch.setattr(server, "_lease_watcher_stop", lease_stop)
    monkeypatch.setattr(server, "_lease_watcher_started", lease_started)
    monkeypatch.setattr(server, "_skin_watcher_started", False)
    monkeypatch.setattr(server, "_note_skin_broadcast", lambda: None)
    monkeypatch.setattr(change_watcher, "_change_wake", change_wake)
    monkeypatch.setattr(change_watcher, "_change_watcher_stop", change_stop)
    monkeypatch.setattr(change_watcher, "_skin_watcher_started", False)
    monkeypatch.setattr(change_watcher, "_peer_attached", server._peer_attached)
    monkeypatch.setattr(methods_display_watch, "_lease_watcher_wake", lease_wake)
    monkeypatch.setattr(methods_display_watch, "_lease_watcher_stop", lease_stop)
    monkeypatch.setattr(methods_display_watch, "_lease_watcher_started", lease_started)
    monkeypatch.setattr(methods_display_watch, "_peer_attached", server._peer_attached, raising=False)
    yield change_watcher, methods_display_watch
    change_stop.set()
    lease_stop.set()


def _run(loop, name="watcher-test"):
    # The real class: ``_captured_loop`` patches ``threading.Thread`` globally to capture the target.
    thread = _REAL_THREAD(target=loop, name=name, daemon=True)
    thread.start()
    return thread


def _wait_until(pred, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_change_watcher_parks_with_zero_peers_and_wakes_on_a_local_signal(fresh_watchers, monkeypatch):
    passed: list[int] = []
    monkeypatch.setattr(server, "_broadcast_skin_if_changed", lambda: None)
    monkeypatch.setattr(server, "_broadcast_watched_changes", lambda: passed.append(1))
    monkeypatch.setattr(server, "_wake_room_drivers", lambda: None)

    loop, _ = _captured_loop(monkeypatch, server._ensure_skin_watcher)
    assert server._peer_attached() is False
    thread = _run(loop)
    try:
        time.sleep(0.35)
        assert passed == [], "a peer-less watcher must not poll"
        server._wake_change_watcher()
        assert _wait_until(lambda: len(passed) == 1), passed
    finally:
        server._change_watcher_stop.set()
        server._change_wake.set()
        thread.join(2)


def test_register_live_transport_wakes_the_parked_watchers(fresh_watchers):
    server._change_wake.clear()
    server._lease_watcher_wake.clear()
    server.register_live_transport(object())
    assert server._change_wake.is_set(), "a newly attached peer must wake the change watcher"
    assert server._lease_watcher_wake.is_set(), "a newly attached peer must wake the lease watcher"


def test_change_watcher_keeps_polling_while_a_peer_is_attached(fresh_watchers, monkeypatch):
    passed: list[int] = []
    monkeypatch.setattr(server, "_broadcast_skin_if_changed", lambda: None)
    monkeypatch.setattr(server, "_broadcast_watched_changes", lambda: passed.append(1))
    monkeypatch.setattr(server, "_wake_room_drivers", lambda: None)
    monkeypatch.setattr(server, "_peer_attached", lambda: True)

    loop, _ = _captured_loop(monkeypatch, server._ensure_skin_watcher)
    thread = _run(loop)
    try:
        assert _wait_until(lambda: len(passed) >= 2, timeout=3.0), passed
    finally:
        server._change_watcher_stop.set()
        server._change_wake.set()
        thread.join(2)


def test_lease_watcher_parks_with_zero_peers_and_wakes_on_register_signal(fresh_watchers, monkeypatch):
    passes: list[int] = []
    monkeypatch.setattr(server, "_poll_lease_files", lambda: passes.append(1))
    monkeypatch.setattr(server, "_poll_idle_screens", lambda: None)
    monkeypatch.setattr(server, "_poll_runtime_files", lambda: None)

    loop, _ = _captured_loop(monkeypatch, server._ensure_lease_watcher)
    assert server._lease_park_timeout() is None, "no screen state: the park is unbounded"
    thread = _run(loop)
    try:
        time.sleep(0.35)
        assert passes == [], "a peer-less lease watcher must not poll"
        server._wake_lease_watcher()
        assert _wait_until(lambda: len(passes) == 1), passes
    finally:
        server._lease_watcher_stop.set()
        server._lease_watcher_wake.set()
        thread.join(2)


def test_lease_watcher_keeps_a_coarse_safety_tick_while_screen_state_exists(fresh_watchers, tmp_path):
    assert server._lease_park_timeout() is None
    (tmp_path / "bot-desktop").mkdir()
    (tmp_path / "bot-desktop" / "env").write_text("DISPLAY=:9\n", encoding="utf-8")
    assert server._lease_park_timeout() == pytest.approx(30.0), (
        "a running/leftover screen keeps the idle-stop safety tick"
    )
