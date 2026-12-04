"""Event-driven process completion: no lost wakeups, no leaked listeners, exactly-once delivery.

These tests pin the concurrency contract of ``ProcessSession.add_completion_listener`` /
``_signal_completion``, the zero-tick ``ProcessRegistry.wait``, multi-process ``wait_any`` and the
delegated-child ``drain_owned_completions``.
"""

import threading
import time

import pytest

import terminal_backends.process_registry as module
from tools import context as interrupt
from terminal_backends.process_registry import ProcessRegistry, ProcessSession, _signal_completion, process_registry
from tools.process_registry_access import resolve_actionable

_SID = "proc_events_0001"


def _session(sid=_SID, **fields) -> ProcessSession:
    fields.setdefault("task_id", "task")
    fields.setdefault("owner_task_id", fields["task_id"])
    return ProcessSession(id=sid, command="cmd", started_at=time.time(), **fields)


def _completion_event(sid, owner) -> dict:
    return {
        "type": "completion", "session_id": sid, "session_key": "", "task_id": owner,
        "owner_task_id": owner, "command": "cmd", "exit_code": 0,
        "completion_reason": "exited", "termination_source": "", "output": "done\n",
    }


@pytest.fixture
def registry(monkeypatch):
    """The process-wide registry, emptied and restored: ``resolve_actionable`` resolves against it."""
    reg = process_registry
    with reg._lock:
        saved = (dict(reg._running), dict(reg._finished),
                 set(reg._completion_consumed), set(reg._poll_observed))
        reg._running.clear()
        reg._finished.clear()
        reg._completion_consumed.clear()
        reg._poll_observed.clear()
    while not reg.completion_queue.empty():
        reg.completion_queue.get_nowait()
    monkeypatch.setattr(reg, "_write_checkpoint", lambda *_a, **_k: None)
    try:
        yield reg
    finally:
        while not reg.completion_queue.empty():
            reg.completion_queue.get_nowait()
        with reg._lock:
            reg._running.clear()
            reg._finished.clear()
            reg._completion_consumed.clear()
            reg._poll_observed.clear()
            reg._running.update(saved[0])
            reg._finished.update(saved[1])
            reg._completion_consumed.update(saved[2])
            reg._poll_observed.update(saved[3])
        with interrupt._lock:
            interrupt._interrupted_threads.clear()
            interrupt._yield_threads.clear()
            interrupt._wake_events.clear()


# ── ProcessSession listeners ────────────────────────────────────────────────────────

def test_signal_fires_each_listener_once_and_clears_it():
    session = _session()
    calls = []
    session.add_completion_listener(lambda: calls.append(1))

    _signal_completion(session)
    _signal_completion(session)  # a duplicate finisher must not refire

    assert calls == [1]
    assert session._completion_event.is_set()
    assert session._completion_listeners == []


def test_listener_registered_after_completion_fires_immediately():
    session = _session()
    _signal_completion(session)
    calls = []

    session.add_completion_listener(lambda: calls.append(1))

    assert calls == [1], "a listener added to an already-finished session must fire at once"
    assert session._completion_listeners == [], "an immediately-fired listener must not be stored"


def test_callbacks_run_outside_the_session_lock_and_may_re_enter():
    """A listener is user code: it must never run under ``session._lock``, or a waiter that
    snapshots output (or re-registers) would deadlock against the finisher."""
    session = _session()
    seen = []
    lock_free = []

    def callback():
        acquired = session._lock.acquire(blocking=False)
        lock_free.append(acquired)
        if acquired:
            session._lock.release()
        session.remove_completion_listener(callback)  # re-entry: must not deadlock
        seen.append(1)

    session.add_completion_listener(callback)
    _signal_completion(session)

    assert lock_free == [True], "callback ran while session._lock was held"
    assert seen == [1]


def test_a_failing_listener_does_not_block_the_others_or_the_event():
    session = _session()
    calls = []

    def broken():
        raise RuntimeError("waiter exploded")

    session.add_completion_listener(broken)
    session.add_completion_listener(lambda: calls.append(1))

    _signal_completion(session)

    assert calls == [1]
    assert session._completion_event.is_set()


def test_remove_listener_is_idempotent():
    session = _session()
    calls = []
    callback = lambda: calls.append(1)
    session.add_completion_listener(callback)

    session.remove_completion_listener(callback)
    session.remove_completion_listener(callback)

    _signal_completion(session)
    assert calls == []
    assert session._completion_listeners == []


def test_register_races_signal_without_losing_a_wakeup():
    """200 interleavings of register-vs-exit: the doorbell always rings."""
    for _ in range(200):
        session = _session()
        fired, started = threading.Event(), threading.Event()

        def _register():
            started.set()
            session.add_completion_listener(fired.set)

        thread = threading.Thread(target=_register, daemon=True)
        thread.start()
        started.wait(5)
        _signal_completion(session)
        thread.join(5)
        assert fired.wait(5), "lost wakeup: the listener never fired"
        assert session._completion_listeners == []


# ── wait(): event-driven parking ───────────────────────────────────────────────────

def _spy_park(registry, monkeypatch):
    """Record every ``wake.wait(timeout)`` made by the waiting thread and flag the park point."""
    parked, calls = threading.Event(), []
    real_wait = threading.Event.wait

    def _spy(self, timeout=None):
        calls.append((threading.current_thread().ident, timeout))
        return real_wait(self, timeout)

    def _mark(_target, remaining):
        parked.set()
        return remaining

    monkeypatch.setattr(threading.Event, "wait", _spy)
    monkeypatch.setattr(registry, "_wait_slice", _mark)
    monkeypatch.setattr(registry, "_wait_any_slice", _mark)
    return parked, calls


def _in_thread(fn):
    box = []

    def _run():
        box.append(fn())

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread, box


def test_wait_parks_on_one_event_without_a_one_hz_tick(registry, monkeypatch):
    session = _session()
    registry._running[session.id] = session
    parked, calls = _spy_park(registry, monkeypatch)

    thread, box = _in_thread(lambda: registry.wait(session.id, timeout=30))
    try:
        assert parked.wait(5), "wait never reached its park"
        waiter_tid = thread.ident
        registry._finish_exited(session, 0)
        thread.join(5)
    finally:
        thread.join(5)

    assert box and box[0]["status"] == "exited", box
    mine = [timeout for tid, timeout in calls if tid == waiter_tid]
    assert 1 <= len(mine) <= 2, f"expected one park, saw {len(mine)}"
    assert all(timeout is None or timeout > 1.5 for timeout in mine), (
        f"a 1 Hz tick is still polling: {mine}")
    assert session._completion_listeners == [], "wait leaked its completion listener"


def test_wait_wakes_immediately_on_interrupt_and_unregisters(registry, monkeypatch):
    session = _session()
    registry._running[session.id] = session
    parked, _calls = _spy_park(registry, monkeypatch)

    thread, box = _in_thread(lambda: registry.wait(session.id, timeout=30))
    try:
        assert parked.wait(5)
        started = time.monotonic()
        interrupt.set_interrupt(True, thread.ident)
        thread.join(5)
        elapsed = time.monotonic() - started
    finally:
        thread.join(5)

    assert box and box[0]["status"] == "interrupted", box
    assert elapsed < 1.0, f"interrupt took {elapsed:.2f}s to release the wait"
    assert session._completion_listeners == []
    assert interrupt._wake_events == {}, "wait leaked its wake event"


def test_wait_wakes_immediately_on_yield_and_unregisters(registry, monkeypatch):
    session = _session()
    registry._running[session.id] = session
    parked, _calls = _spy_park(registry, monkeypatch)

    thread, box = _in_thread(lambda: registry.wait(session.id, timeout=30))
    try:
        assert parked.wait(5)
        started = time.monotonic()
        interrupt.request_yield(thread.ident)
        thread.join(5)
        elapsed = time.monotonic() - started
    finally:
        thread.join(5)

    assert box and box[0]["status"] == "interrupted" and box[0]["process_running"] is True, box
    assert elapsed < 1.0, f"yield took {elapsed:.2f}s to release the wait"
    assert session._completion_listeners == []
    assert interrupt._wake_events == {}


def test_wait_timeout_leaves_no_listener_or_wake_event(registry, monkeypatch):
    session = _session()
    registry._running[session.id] = session

    result = registry.wait(session.id, timeout=1)

    assert result["status"] == "timeout" and result["process_running"] is True
    assert session._completion_listeners == []
    assert interrupt._wake_events == {}


# ── wait_any() ─────────────────────────────────────────────────────────────────────

def test_wait_any_returns_the_first_exit_with_still_running(registry):
    done, running = _session("proc_any_done"), _session("proc_any_running")
    done.mark_exited(0)
    done.append_output("done\n")
    registry._running[running.id] = running
    registry._finished[done.id] = done

    result = registry.wait_any([running.id, done.id], timeout=5, task_id="task")

    assert result["status"] == "exited"
    assert result["session_id"] == done.id
    assert result["still_running"] == [running.id]
    assert registry.is_completion_consumed(done.id)
    assert not registry.is_completion_consumed(running.id)


def test_wait_any_rejects_an_unauthorized_id_without_leaking_it(registry, monkeypatch):
    # The compression-lineage lookup needs the session store; this test is about the refusal path.
    monkeypatch.setattr("terminal_backends.process_registry_results._owns_result", lambda *_a, **_k: False)
    foreign = _session("proc_any_foreign", task_id="other", owner_task_id="other-owner")
    registry._running[foreign.id] = foreign

    allowed, _resolved = resolve_actionable(foreign.id, "mine")
    result = registry.wait_any([foreign.id], timeout=1, task_id="mine")

    assert allowed is False, "the ownership gate itself must refuse this id"
    assert result["status"] == "not_found"
    # Same shape as a miss: the refusal is not distinguishable from a nonexistent id.
    assert result["error"].startswith("No process with ID")
    assert registry.is_completion_consumed(foreign.id) is False


def test_wait_any_waits_on_an_authorized_session_and_reports_timeout(registry):
    running = _session("proc_any_wait")
    registry._running[running.id] = running

    result = registry.wait_any([running.id], timeout=1, task_id="task")

    assert result["status"] == "timeout" and result["still_running"] == [running.id]
    assert running._completion_listeners == [], "wait_any leaked a listener"


def test_wait_any_is_woken_by_the_exit_signal(registry, monkeypatch):
    running = _session("proc_any_wake")
    registry._running[running.id] = running
    parked, calls = _spy_park(registry, monkeypatch)

    thread, box = _in_thread(lambda: registry.wait_any([running.id], timeout=30, task_id="task"))
    try:
        assert parked.wait(5), "wait_any never reached its park"
        waiter_tid = thread.ident
        registry._finish_exited(running, 0)
        thread.join(5)
    finally:
        thread.join(5)

    assert box and box[0]["status"] == "exited" and box[0]["session_id"] == running.id, box
    mine = [timeout for tid, timeout in calls if tid == waiter_tid]
    assert all(timeout is None or timeout > 1.5 for timeout in mine), f"ticking park: {mine}"
    assert running._completion_listeners == []


def test_wait_any_claims_exactly_once_across_concurrent_callers(registry):
    done = _session("proc_any_exactly_once")
    done.mark_exited(0)
    registry._finished[done.id] = done
    results, start = [], threading.Barrier(3)

    def _call():
        start.wait(5)
        results.append(registry.wait_any([done.id], timeout=2, task_id="task"))

    threads = [threading.Thread(target=_call, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    start.wait(5)
    for thread in threads:
        thread.join(10)

    statuses = sorted(result["status"] for result in results)
    assert statuses == ["already_consumed", "exited"], statuses


# ── drain_owned_completions(): delegated children ───────────────────────────────────

def test_drain_takes_only_owned_notify_sessions_and_consumes_them(registry):
    owned = _session("proc_drain_mine", notify_on_complete=True)
    owned.mark_exited(0)
    registry._finished[owned.id] = owned
    foreign = _session("proc_drain_foreign", notify_on_complete=True, task_id="other",
                       owner_task_id="other-owner")
    foreign.mark_exited(0)
    registry._finished[foreign.id] = foreign
    registry.completion_queue.put(_completion_event(owned.id, "sa-child"))
    registry.completion_queue.put(_completion_event(foreign.id, "other-owner"))

    drained = registry.drain_owned_completions(["sa-child"])

    assert [evt["session_id"] for evt in drained] == [owned.id]
    assert registry.is_completion_consumed(owned.id)
    assert not registry.is_completion_consumed(foreign.id)
    # The foreign event is still available for its own consumer; the drained one is gone.
    remaining = [registry.completion_queue.get_nowait()["session_id"]]
    assert remaining == [foreign.id]


def test_drain_is_exactly_once_with_wait(registry):
    session = _session("proc_drain_after_wait", notify_on_complete=True)
    session.mark_exited(0)
    registry._finished[session.id] = session
    registry.completion_queue.put(_completion_event(session.id, "sa-child"))

    assert registry.wait(session.id, timeout=1)["status"] == "exited"
    assert registry.drain_owned_completions(["sa-child"]) == []
    assert registry.completion_queue.empty(), "an already-consumed completion was requeued"


def test_drain_skips_a_completion_still_finalizing(registry):
    session = _session("proc_drain_finalizing", notify_on_complete=True)
    session.mark_exited(0)
    session._reader_finish_requested.set()
    session._reader_thread = type("T", (), {"is_alive": lambda _self: True})()
    registry._running[session.id] = session
    registry.completion_queue.put(_completion_event(session.id, "sa-child"))

    assert registry.drain_owned_completions(["sa-child"]) == []
    assert not registry.is_completion_consumed(session.id)
    assert registry.completion_queue.qsize() == 1, "an unready completion must stay for later"


def test_drain_ignores_a_handed_off_process(registry):
    """``handoff`` rewrites the owner to the parent: the child must not consume it."""
    session = _session("proc_drain_handoff", notify_on_complete=True,
                       task_id="parent-task", owner_task_id="parent-task")
    session.mark_exited(0)
    registry._finished[session.id] = session
    registry.completion_queue.put(_completion_event(session.id, "parent-task"))

    assert registry.drain_owned_completions(["sa-child"]) == []
    assert registry.completion_queue.qsize() == 1


def test_a_child_process_never_pins_the_parent_reaper(registry):
    """``awaits_notification`` keys on the RAW owner, so a child's ``sa-`` process cannot keep the
    parent session alive."""
    from agent.completion_notices.awaiting import awaits_notification

    child = _session("proc_child_running", notify_on_complete=True, task_id="sa-child",
                     owner_task_id="sa-child")
    registry._running[child.id] = child

    assert awaits_notification(registry, ["sa-child"]) is True
    assert awaits_notification(registry, ["parent-task"]) is False


def test_format_owned_completions_renders_a_single_import_block():
    from agent.completion_notices.rendering import format_owned_completions

    text = format_owned_completions([_completion_event("proc_fmt", "sa-child")])

    assert text.startswith("[IMPORTANT: Background process proc_fmt")
    assert "done" in text
