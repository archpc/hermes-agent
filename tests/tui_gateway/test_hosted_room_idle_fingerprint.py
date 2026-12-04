"""Idle DB+WAL fingerprint gating and lease-pruning tests for HostedRoomRuntime (#17)."""

import sqlite3
import time

from persistence.gateway.hosted_rooms import DriverLease, RoomUnavailableError
from tui_gateway.hosted_room_driver import HostedRoomBinding, HostedRoomRuntime


class _DummyStore:
    pass


def _touch_sqlite(db_path, sql: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(sql)
        conn.commit()
    finally:
        conn.close()


def test_idle_runtime_skips_unchanged_db_and_wakes_on_change_or_wakeup(tmp_path):
    db_path = tmp_path / "state.db"
    _touch_sqlite(db_path, "CREATE TABLE IF NOT EXISTS t (x INTEGER)")

    calls = []
    maintains = []
    runtime = HostedRoomRuntime(
        store=_DummyStore(),
        placement=object(),  # type: ignore[arg-type]
        rooms=lambda: (calls.append(time.monotonic()) or ()),
        turn_lock=lambda _p: None,  # type: ignore[arg-type, return-value]
        rpc=object(),  # type: ignore[arg-type]
        maintain=lambda: maintains.append(1) or 0,
        poll_interval_seconds=0.02,
        db_path=db_path,
    )
    runtime.start()
    try:
        deadline = time.monotonic() + 2.0
        while runtime.status()["cycles"] < 5 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert runtime.status()["cycles"] >= 5
        assert len(calls) == 1
        assert len(maintains) >= 5

        runtime.wakeup()
        deadline = time.monotonic() + 2.0
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 2

        _touch_sqlite(db_path, "INSERT INTO t VALUES (1)")
        deadline = time.monotonic() + 2.0
        while len(calls) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 3
    finally:
        assert runtime.stop(timeout=2.0)


def test_disbanded_room_prunes_stale_lease_and_reengages_idle_skip(tmp_path):
    db_path = tmp_path / "state.db"
    _touch_sqlite(db_path, "CREATE TABLE IF NOT EXISTS t (x INTEGER)")

    calls = []
    bindings_box = [[HostedRoomBinding("room-1", "gw-1", 1)]]
    runtime = HostedRoomRuntime(
        store=_DummyStore(),
        placement=object(),  # type: ignore[arg-type]
        rooms=lambda: (calls.append(1) or tuple(bindings_box[0])),
        turn_lock=lambda _p: None,  # type: ignore[arg-type, return-value]
        rpc=object(),  # type: ignore[arg-type]
        poll_interval_seconds=0.02,
        db_path=db_path,
    )
    # Seed a cached lease for room-1 (as if _process_room previously leased it)
    runtime._leases["room-1"] = DriverLease(
        room_id="room-1", gateway_id="gw-1", authority_epoch=1,
        process_generation="gen-1", lease_generation=1, expires_at=time.time() + 30.0,
    )
    runtime._run_room_once = lambda _b: None  # type: ignore[method-assign]
    runtime.start()
    try:
        deadline = time.monotonic() + 2.0
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "room-1" in runtime._leases

        # Disband room-1: bindings becomes empty, stale lease must be pruned and skip re-engaged.
        bindings_box[0] = []
        time.sleep(0.05)
        count_after_disband = len(calls)
        time.sleep(0.15)
        assert "room-1" not in runtime._leases
        assert len(calls) <= count_after_disband + 1
    finally:
        assert runtime.stop(timeout=2.0)


def test_release_idle_leases_drops_even_when_room_disbanded(monkeypatch):
    from gateway import hosted_room_driver as state

    runtime = HostedRoomRuntime(
        store=_DummyStore(),
        placement=object(),  # type: ignore[arg-type]
        rooms=(),
        turn_lock=lambda _p: None,  # type: ignore[arg-type, return-value]
        rpc=object(),  # type: ignore[arg-type]
    )
    runtime._leases["disbanded"] = DriverLease(
        room_id="disbanded", gateway_id="gw-1", authority_epoch=1,
        process_generation="gen-1", lease_generation=1, expires_at=time.time() + 30.0,
    )
    monkeypatch.setattr(
        state, "release_lease",
        lambda *_a, **_kw: (_ for _ in ()).throw(RoomUnavailableError("hosted room is disbanded")),
    )
    runtime._release_idle_leases()
    assert runtime._leases == {}


def test_stop_then_start_runs_at_least_one_cycle(tmp_path):
    db_path = tmp_path / "state.db"
    _touch_sqlite(db_path, "CREATE TABLE IF NOT EXISTS t (x INTEGER)")

    calls = []
    runtime = HostedRoomRuntime(
        store=_DummyStore(),
        placement=object(),  # type: ignore[arg-type]
        rooms=lambda: (calls.append(1) or ()),
        turn_lock=lambda _p: None,  # type: ignore[arg-type, return-value]
        rpc=object(),  # type: ignore[arg-type]
        poll_interval_seconds=0.02,
        db_path=db_path,
    )
    runtime.start()
    deadline = time.monotonic() + 2.0
    while len(calls) < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert runtime.stop(timeout=2.0)
    before_restart = len(calls)

    runtime.start()
    try:
        deadline = time.monotonic() + 2.0
        while len(calls) <= before_restart and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) > before_restart
    finally:
        assert runtime.stop(timeout=2.0)


def test_pending_retry_deadline_bypasses_idle_skip(tmp_path):
    db_path = tmp_path / "state.db"
    _touch_sqlite(db_path, "CREATE TABLE IF NOT EXISTS t (x INTEGER)")

    calls = []
    binding = HostedRoomBinding("room-1", "gw-1", 1)
    runtime = HostedRoomRuntime(
        store=_DummyStore(),
        placement=object(),  # type: ignore[arg-type]
        rooms=lambda: (calls.append(1) or (binding,)),
        turn_lock=lambda _p: None,  # type: ignore[arg-type, return-value]
        rpc=object(),  # type: ignore[arg-type]
        poll_interval_seconds=0.02,
        db_path=db_path,
    )
    runtime._run_room_once = lambda _b: None  # type: ignore[method-assign]
    runtime._unavailable_route_retries[("room-1", "member-1")] = {
        "delay": 0.05,
        "next_attempt_at": time.time() + 0.05,
    }
    runtime.start()
    try:
        deadline = time.monotonic() + 2.0
        while runtime.status()["cycles"] < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert runtime.status()["cycles"] >= 4
        assert len(calls) >= 4
    finally:
        assert runtime.stop(timeout=2.0)


def test_wal_change_invalidates_idle_fingerprint(tmp_path):
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.commit()

    calls = []
    runtime = HostedRoomRuntime(
        store=_DummyStore(),
        placement=object(),  # type: ignore[arg-type]
        rooms=lambda: (calls.append(1) or ()),
        turn_lock=lambda _p: None,  # type: ignore[arg-type, return-value]
        rpc=object(),  # type: ignore[arg-type]
        poll_interval_seconds=0.02,
        db_path=db_path,
    )
    runtime.start()
    try:
        deadline = time.monotonic() + 2.0
        while runtime.status()["cycles"] < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 1

        conn.execute("INSERT INTO t VALUES (42)")
        conn.commit()
        deadline = time.monotonic() + 2.0
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 2
    finally:
        assert runtime.stop(timeout=2.0)
        conn.close()
