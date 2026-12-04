"""Idle quiescence regressions (ADR-001, campaign stack-energy-perf-2026-12).

Deterministic, offline: no sleeping on wall-clock windows larger than a few hundred ms, no network.

Covered:
* ``_interruptible_sleep`` / ``_sleep_between_ticks`` arm ONE timer per interval and wake the moment
  the runner's stop event is set (the old bodies armed one timer per second).
* ``_drain_control_watcher`` dispatches ZERO ``asyncio.to_thread`` hops while the marker is absent,
  and still reacts as soon as it is created/removed.
* The ``(mtime_ns, size, ino)`` gate: an unchanged database behind an empty pass performs no query,
  a write (or a new ``-wal``) runs it again, and a stat failure fails open.
* The handoff watcher and the kanban notifier poll stop touching SQLite across repeated idle ticks.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import types
from pathlib import Path

import pytest

from gateway import run_shutdown
from gateway import idle_watch
from gateway.idle_watch import StatFingerprintGate, db_change_gate, wait_for_stop_or_interval
from gateway.run import GatewayRunner
from gateway.run_watchers import _interruptible_sleep


def _runner(**extra):
    runner = types.SimpleNamespace(_running=True)
    runner.__dict__.update(extra)
    return runner


# ---------------------------------------------------------------------------
# 1. One timer per interval, instant stop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interruptible_sleep_arms_one_timer_per_interval(monkeypatch):
    """A 5 s wait must arm ONE timer, not five, when nothing stops it."""
    calls: list[float] = []
    real_sleep = asyncio.sleep

    async def counted(delay, *a, **k):
        calls.append(delay)
        await real_sleep(delay, *a, **k)

    monkeypatch.setattr(asyncio, "sleep", counted)
    started = time.monotonic()
    await _interruptible_sleep(_runner(), 0.12)
    assert len(calls) == 1, calls
    assert calls[0] == pytest.approx(0.12)
    assert time.monotonic() - started < 1.0


@pytest.mark.asyncio
async def test_stop_signal_wakes_a_parked_watcher_immediately(monkeypatch):
    """A 300 s wait resolved by ``signal_stop`` returns in milliseconds (one timer, no slicing)."""
    runner = _runner()
    task = asyncio.ensure_future(wait_for_stop_or_interval(runner, 300))
    await asyncio.sleep(0.02)
    assert not task.done()
    started = time.monotonic()
    idle_watch.signal_stop(runner)
    assert await asyncio.wait_for(task, timeout=2) is True
    assert time.monotonic() - started < 0.5


@pytest.mark.asyncio
async def test_reset_stop_events_rearms_a_restarted_runner():
    runner = _runner()
    idle_watch.signal_stop(runner)
    assert idle_watch.runner_stop_event(runner).is_set()
    idle_watch.reset_stop_events(runner)
    assert not idle_watch.runner_stop_event(runner).is_set()


# ---------------------------------------------------------------------------
# 2. Drain control: no thread hop while the marker is absent
# ---------------------------------------------------------------------------


class _DrainRunner:
    def __init__(self):
        self._running = True
        self._external_drain_active = False
        self.entered = 0
        self.exited = 0
        self.persisted = 0

    def _enter_external_drain(self):
        self.entered += 1
        self._external_drain_active = True

    def _exit_external_drain(self):
        self.exited += 1
        self._external_drain_active = False

    def _persist_active_agents(self):
        self.persisted += 1


@pytest.mark.asyncio
async def test_drain_watcher_never_hops_the_pool_while_the_marker_is_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = _DrainRunner()
    hop = run_shutdown.asyncio.to_thread
    hops: list = []

    async def counted(fn, *a, **k):
        hops.append(fn)
        return await hop(fn, *a, **k)

    monkeypatch.setattr(run_shutdown.asyncio, "to_thread", counted)

    task = asyncio.ensure_future(run_shutdown.GatewayShutdownMixin._drain_control_watcher(runner, interval=0.05))
    await asyncio.sleep(0.3)
    assert hops == [], "marker absent must not dispatch a thread-pool hop"
    assert runner.entered == 0

    # Creating the marker must be noticed at once (kqueue on Darwin/FreeBSD, one interval elsewhere).
    from gateway import drain_control as dc
    dc.write_drain_request()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not runner._external_drain_active:
        await asyncio.sleep(0.02)
    assert runner._external_drain_active is True
    assert len(hops) == 1

    (tmp_path / ".drain_request.json").unlink()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and runner._external_drain_active:
        await asyncio.sleep(0.02)
    assert runner._external_drain_active is False

    runner._running = False
    idle_watch.signal_stop(runner)
    await asyncio.wait_for(task, timeout=3)


# ---------------------------------------------------------------------------
# 3. Stat gate: unchanged database => no query; write => query
# ---------------------------------------------------------------------------


def _make_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    conn.execute("INSERT INTO t (v) VALUES ('a')")
    conn.commit()
    conn.close()


def test_stat_gate_skips_an_unchanged_empty_database(tmp_path):
    db = tmp_path / "state.db"
    _make_db(db)
    gate = db_change_gate("test-unchanged", db)
    assert gate.due() is True  # first pass: no baseline
    gate.record(had_work=False)
    assert gate.due() is False  # unchanged + empty: no query
    assert gate.due() is False


def test_stat_gate_runs_after_a_write(tmp_path):
    db = tmp_path / "state.db"
    _make_db(db)
    gate = db_change_gate("test-write", db)
    assert gate.due() is True
    gate.record(had_work=False)
    assert gate.due() is False

    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO t (v) VALUES ('b')")  # WAL append: moves -wal
    conn.commit()
    conn.close()
    assert gate.due() is True, "a committed write must run the real query again"


def test_stat_gate_runs_when_the_wal_appears(tmp_path):
    db = tmp_path / "state.db"
    _make_db(db)
    wal = db.with_name(db.name + "-wal")
    wal.write_bytes(b"")  # sidecar present: absence is not a stat failure
    gate = StatFingerprintGate(lambda: (db, wal), required=lambda: (db,))
    gate.due()
    gate.record(had_work=False)
    assert gate.due() is False
    wal.write_bytes(b"x")  # the WAL moves
    assert gate.due() is True


def test_stat_gate_always_queries_a_missing_database(tmp_path):
    """A database that is not there yet is "cannot prove unchanged", never "idle"."""
    db = tmp_path / "never-created.db"
    gate = db_change_gate("test-missing-db", db)
    gate.due()
    gate.record(had_work=False)
    assert gate.due() is True


def test_stat_gate_fails_open_on_a_stat_failure(tmp_path, monkeypatch):
    db = tmp_path / "state.db"
    _make_db(db)
    gate = db_change_gate("test-fail-open", db)
    assert gate.due() is True
    gate.record(had_work=False)
    assert gate.due() is False

    real_stat = idle_watch.os.stat

    def boom(path, *a, **k):
        if str(path) == str(db):
            raise PermissionError("denied")
        return real_stat(path, *a, **k)

    monkeypatch.setattr(idle_watch.os, "stat", boom)
    assert gate.due() is True, "an unstattable database must not be read as unchanged"


def test_stat_gate_forces_a_query_after_a_pass_that_found_work(tmp_path):
    db = tmp_path / "state.db"
    _make_db(db)
    gate = db_change_gate("test-had-work", db)
    gate.due()
    gate.record(had_work=True)
    assert gate.due() is True  # work seen: never skip


def test_stat_gate_safety_interval_rechecks(tmp_path, monkeypatch):
    db = tmp_path / "state.db"
    _make_db(db)
    gate = db_change_gate("test-safety", db, safety_interval=0.05)
    gate.due()
    gate.record(had_work=False)
    assert gate.due() is False
    time.sleep(0.08)
    assert gate.due() is True, "the conservative safety interval must re-run the query"


# ---------------------------------------------------------------------------
# 3b. Handoff watcher: zero queries across repeated idle ticks
# ---------------------------------------------------------------------------


def _handoff_runner(home: Path, coordination, ticks: int):
    states = iter([True] * ticks + [False])

    class _Running:
        def __bool__(self):
            try:
                return next(states)
            except StopIteration:
                return False

    runner = types.SimpleNamespace(
        persistence=types.SimpleNamespace(aio=types.SimpleNamespace(coordination=coordination)),
        _running=_Running(),
        _process_handoff=lambda row, profile_name=None: None,
    )
    return runner


class _CountingCoordination:
    def __init__(self, home: Path, *, on_first=None):
        self.home = home
        self.polls = 0
        self.on_first = on_first

    async def list_pending_handoffs(self):
        self.polls += 1
        if self.polls == 1 and self.on_first is not None:
            self.on_first()
        return ()

    async def claim_handoff(self, *, session_id):  # pragma: no cover - no rows
        return True


@pytest.mark.asyncio
async def test_handoff_watcher_runs_no_sqlite_query_across_idle_ticks(tmp_path, monkeypatch):
    from gateway import run

    async def _no_sleep(_seconds):
        return None

    monkeypatch.setattr(run.asyncio, "sleep", _no_sleep)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))  # the root poll reads the launch profile's store
    (tmp_path / "state.db").write_bytes(b"")  # a store exists and does not move
    coordination = _CountingCoordination(tmp_path)
    runner = _handoff_runner(tmp_path, coordination, ticks=5)
    coro = run.GatewayRunner._handoff_watcher(runner, interval=0.0)
    await asyncio.wait_for(coro, timeout=5)
    assert coordination.polls == 1, f"unchanged state.db was re-queried {coordination.polls} times"


@pytest.mark.asyncio
async def test_handoff_watcher_queries_again_as_soon_as_the_store_moves(tmp_path, monkeypatch):
    from gateway import run

    async def _no_sleep(_seconds):
        return None

    monkeypatch.setattr(run.asyncio, "sleep", _no_sleep)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = tmp_path / "state.db"
    db.write_bytes(b"")
    # The first pass writes to the store (a CLI handoff request landing mid-pass): the next tick
    # must query again rather than trust the pre-pass fingerprint.
    coordination = _CountingCoordination(tmp_path, on_first=lambda: db.write_bytes(b"row"))
    runner = _handoff_runner(tmp_path, coordination, ticks=3)
    coro = run.GatewayRunner._handoff_watcher(runner, interval=0.0)
    await asyncio.wait_for(coro, timeout=5)
    assert coordination.polls >= 2, "a state.db write must be picked up on the next tick"


# ---------------------------------------------------------------------------
# 3c. Kanban notifier: an unchanged board is never probed twice
# ---------------------------------------------------------------------------


def test_kanban_notifier_probes_an_unchanged_board_once(tmp_path, monkeypatch):
    from gateway.kanban_watchers_notifier import _notifier_collect
    from gateway.config import Platform
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    db_path = tmp_path / "board.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    kb.init_db()

    calls: list[int] = []
    real_count = kbn.count_notify_subs

    def counted(*a, **k):
        calls.append(1)
        return real_count(*a, **k)

    monkeypatch.setattr(kbn, "count_notify_subs", counted)

    runner = types.SimpleNamespace(
        adapters={Platform.TELEGRAM: object()},
        _profile_adapters={},
        config=None,
        _owns_kanban_dispatcher_lock=lambda: True,
        _active_profile_name=lambda: "default",
    )
    for _ in range(3):
        assert _notifier_collect(runner, kb, notifier_profile="default", gc_due=False, gc_retention_days=30) == []
    # The first pass(es) warm the board (schema/WAL creation moves the file once); from then on an
    # unchanged board is never probed again.
    settled = len(calls)
    for _ in range(5):
        assert _notifier_collect(runner, kb, notifier_profile="default", gc_due=False, gc_retention_days=30) == []
    assert len(calls) == settled, f"unchanged kanban.db re-probed {len(calls) - settled} times"

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="new", assignee="worker")
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1")
    finally:
        conn.close()
    _notifier_collect(runner, kb, notifier_profile="default", gc_due=False, gc_retention_days=30)
    assert len(calls) == settled + 1, "a new subscription must re-open the probe at once"
