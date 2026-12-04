"""The gateway process watcher parks on the completion signal instead of a 5 s tick.

``_watch_process`` used to sleep ``check_interval`` seconds before every state check, so an exit
was noticed up to 5 s late. It now bridges ``ProcessSession.add_completion_listener`` onto an
``asyncio.Event`` and wakes in well under a frame; only ``all`` mode keeps a timed park, and only
to coalesce interim output.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import terminal_backends.process_registry as pr_module
from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from terminal_backends.process_registry import ProcessRegistry, ProcessSession

#: An event-driven wake must land well inside a frame; the old 5 s tick could never do this.
_WAKE_BUDGET_SECONDS = 0.05


class AdmittingHandler(AsyncMock):
    async def _execute_mock_call(self, event, *args, **kwargs):
        result = await super()._execute_mock_call(event, *args, **kwargs)
        event._gateway_accepted = True
        return result


def _build_runner(monkeypatch, tmp_path, mode: str) -> GatewayRunner:
    (tmp_path / "config.yaml").write_text(
        f"display:\n  background_process_notifications: {mode}\n", encoding="utf-8")
    import gateway.run as gateway_run
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    runner = GatewayRunner(GatewayConfig())
    adapter = SimpleNamespace(send=AsyncMock(), handle_message=AdmittingHandler(), _active_sessions={})
    runner.adapters[Platform.TELEGRAM] = adapter
    return runner


def _watcher(session_id: str, *, check_interval: int = 5, agent_notify: bool = False) -> dict:
    return {"session_id": session_id, "check_interval": check_interval, "platform": "telegram",
            "chat_id": "123", "notify_on_complete": agent_notify}


def _session(sid: str) -> ProcessSession:
    session = ProcessSession(id=sid, command="echo done", task_id="task", started_at=time.time())
    session.append_output("done\n")
    return session


def _install_registry(monkeypatch, session: ProcessSession) -> ProcessRegistry:
    registry = ProcessRegistry()
    registry._running[session.id] = session
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)
    # The durable receipt write is not the wake path; keeping it out of the measurement keeps the
    # latency assertion about the event bridge alone.
    monkeypatch.setattr(pr_module, "save_completed_result", lambda *_a, **_k: None)
    monkeypatch.setattr(pr_module, "process_registry", registry)
    return registry


async def _await_until(predicate, *, budget: int = 500) -> None:
    """Yield to the loop until *predicate* holds — no wall-clock sleeping."""
    for _ in range(budget):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never became true")


def _spy_park(runner, monkeypatch):
    """Record each park's timeout and the instant the bridge returns (i.e. the wake itself).

    Delivery after the wake runs the real formatter and adapter and is not what these tests
    measure: the latency budget is the event bridge, not the message rendering."""
    timeouts, woken = [], []
    real = runner._await_process_exit

    async def _spy(session, timeout):
        timeouts.append(timeout)
        result = await real(session, timeout)
        woken.append(time.monotonic())
        return result

    monkeypatch.setattr(runner, "_await_process_exit", _spy)
    return timeouts, woken


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_notify", [False, True])
async def test_concise_watcher_wakes_on_exit_without_a_timer(monkeypatch, tmp_path, agent_notify):
    session = _session("proc_concise")
    registry = _install_registry(monkeypatch, session)
    runner = _build_runner(monkeypatch, tmp_path, "concise")
    runner._enqueue_process_completion_notification = AsyncMock(return_value=True)
    timeouts, woken = _spy_park(runner, monkeypatch)

    task = asyncio.create_task(runner._run_process_watcher(_watcher(session.id, agent_notify=agent_notify)))
    await _await_until(lambda: session._completion_listeners)
    started = time.monotonic()
    registry._finish_exited(session, 0)  # marks exited, then signals completion
    await asyncio.wait_for(task, 5)
    elapsed = time.monotonic() - started

    assert session.exited
    assert timeouts == [None], f"concise mode must park with no timer, saw {timeouts}"
    assert woken and woken[0] - started < _WAKE_BUDGET_SECONDS, (
        f"watcher woke {(woken[0] - started) * 1000:.0f} ms after the exit")
    assert elapsed < 1.0, f"delivery took {elapsed * 1000:.0f} ms"
    assert session._completion_listeners == [], "the watcher leaked its completion listener"
    adapter = runner.adapters[Platform.TELEGRAM]
    if agent_notify:
        runner._enqueue_process_completion_notification.assert_awaited_once()
    else:
        adapter.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_all_mode_parks_with_the_coalescing_window_and_still_wakes_on_exit(monkeypatch, tmp_path):
    session = _session("proc_all_mode")
    registry = _install_registry(monkeypatch, session)
    runner = _build_runner(monkeypatch, tmp_path, "all")
    timeouts, woken = _spy_park(runner, monkeypatch)

    task = asyncio.create_task(runner._run_process_watcher(_watcher(session.id)))
    await _await_until(lambda: session._completion_listeners)
    assert timeouts == [5], "all mode keeps the interval window for interim-output coalescing"
    started = time.monotonic()
    registry._finish_exited(session, 0)  # marks exited, then signals completion
    await asyncio.wait_for(task, 5)

    assert woken and woken[0] - started < _WAKE_BUDGET_SECONDS, (
        f"all-mode watcher woke {(woken[0] - started) * 1000:.0f} ms after the exit")
    assert session._completion_listeners == []


@pytest.mark.asyncio
async def test_cancelling_the_watcher_unregisters_its_listener(monkeypatch, tmp_path):
    """/new, a restart or a scope refusal cancels the watcher: nothing may stay registered."""
    session = _session("proc_cancel")
    _install_registry(monkeypatch, session)
    runner = _build_runner(monkeypatch, tmp_path, "concise")

    task = asyncio.create_task(runner._run_process_watcher(_watcher(session.id)))
    await _await_until(lambda: session._completion_listeners)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert session._completion_listeners == [], "a cancelled watcher left its listener behind"


@pytest.mark.asyncio
async def test_a_closed_loop_is_swallowed_not_raised(monkeypatch, tmp_path):
    """The exit can land while the gateway loop is closing; the bridge must not raise there."""
    session = _session("proc_closed_loop")
    registry = _install_registry(monkeypatch, session)
    runner = _build_runner(monkeypatch, tmp_path, "concise")
    loop = asyncio.get_running_loop()

    def _refuse(*_a, **_k):
        raise RuntimeError("Event loop is closed")

    task = asyncio.create_task(runner._run_process_watcher(_watcher(session.id)))
    await _await_until(lambda: session._completion_listeners)
    monkeypatch.setattr(loop, "call_soon_threadsafe", _refuse)
    registry._finish_exited(session, 0)  # fires the listener on this thread
    await asyncio.sleep(0)  # let any raised error surface

    assert not task.done(), "the watcher ended on a closed-loop RuntimeError"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert session._completion_listeners == []


@pytest.mark.asyncio
async def test_a_detached_host_session_keeps_a_bounded_recheck(monkeypatch, tmp_path):
    """A recovered PID has no pipe and no reader: only a recheck can discover its exit."""
    session = _session("proc_detached")
    session.detached = True
    session.pid_scope = "host"
    registry = _install_registry(monkeypatch, session)
    monkeypatch.setattr(registry, "_detached_host_fate", lambda *_a, **_k: "running")
    runner = _build_runner(monkeypatch, tmp_path, "concise")
    started = time.monotonic()
    await runner._await_process_exit(session, None)  # nothing can signal: bounded recheck
    elapsed = time.monotonic() - started

    assert 0.5 < elapsed < 2.5, f"expected one ~1s recheck, took {elapsed:.2f}s"
    assert session._completion_listeners == []


def test_gateway_watch_drain_preserves_unconsumed_delegated_child_completions(monkeypatch):
    """_drain_gateway_watch_events must not discard unconsumed delegated-child completions:
    children have no gateway watcher and drain their own completions intra-turn."""
    import queue as queue_mod
    import terminal_backends.process_registry as pr_module
    from gateway.run import _drain_gateway_watch_events
    from terminal_backends.process_registry import ProcessRegistry

    reg = ProcessRegistry()
    reg._write_checkpoint = lambda *_a, **_k: None
    monkeypatch.setattr(pr_module, "process_registry", reg)

    consumed_child = _session("proc_child_done")
    consumed_child.owner_task_id = "sa-0-done"
    reg._finished[consumed_child.id] = consumed_child
    reg._completion_consumed.add(consumed_child.id)

    q = queue_mod.Queue()
    live_child_evt = {"type": "completion", "session_id": "proc_child_live", "owner_task_id": "sa-0-live"}
    subagent_prefix_evt = {"type": "completion", "session_id": "proc_child_sub", "owner_task_id": "subagent-0-live"}
    consumed_child_evt = {"type": "completion", "session_id": consumed_child.id, "owner_task_id": "sa-0-done"}
    parent_evt = {"type": "completion", "session_id": "proc_parent", "owner_task_id": "task-parent"}
    watch_evt = {"type": "watch_match", "session_id": "proc_parent", "pattern": "READY"}

    for evt in (live_child_evt, subagent_prefix_evt, consumed_child_evt, parent_evt, watch_evt):
        q.put(evt)

    drained_watches = _drain_gateway_watch_events(q)
    assert drained_watches == [watch_evt]

    remaining = []
    while not q.empty():
        remaining.append(q.get_nowait())
    assert remaining == [live_child_evt, subagent_prefix_evt]


def test_consumed_completion_admission_pruning_and_folding(monkeypatch):
    """Canonical gateway admissions must skip or prune completions already consumed via wait/wait_any/log."""
    import json
    import terminal_backends.process_registry as pr_module
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.session import SessionSource
    from gateway.run_notifications import _mark_internal_notification
    from gateway.session_automation import (
        _fold_completion,
        completion_admission_all_consumed,
        prune_consumed_process_completions,
    )
    from terminal_backends.process_registry import ProcessRegistry

    reg = ProcessRegistry()
    reg._write_checkpoint = lambda *_a, **_k: None
    monkeypatch.setattr(pr_module, "process_registry", reg)

    id_a = json.dumps(["completion", "proc_a", 100.0], separators=(",", ":"))
    id_b = json.dumps(["completion", "proc_b", 101.0], separators=(",", ":"))
    id_c = json.dumps(["completion", "proc_c", 102.0], separators=(",", ":"))

    body_a = "[IMPORTANT: Background process proc_a completed normally (exit code 0).\nOutput:\nA_OUT]"
    body_b = "[IMPORTANT: Background process proc_b completed normally (exit code 0).\nOutput:\nB_OUT]"
    body_c = "[IMPORTANT: Background process proc_c completed normally (exit code 0).\nOutput:\nC_OUT]"

    waiting_a = {
        "admission_id": "adm-1",
        "request_id": id_a,
        "payload": {
            "text": _mark_internal_notification(body_a),
            "local_automation_v1": {
                "identity": id_a,
                "owner": "sess-1",
                "route": "local:sess-1",
                "target": "sess-1",
                "display_text": "Background process completed",
            },
        },
    }

    # Single unconsumed -> keep; once consumed -> all_consumed & skip
    assert not completion_admission_all_consumed(waiting_a)
    skip, kept = prune_consumed_process_completions(waiting_a)
    assert skip is False and kept is waiting_a

    # Fold B onto A, then C onto (A, B)
    source = SessionSource(platform=Platform.LOCAL, chat_id="sess-1", user_id="u1")
    evt_b = MessageEvent(
        text=_mark_internal_notification(body_b),
        source=source,
        message_type=MessageType.TEXT,
        internal=True,
        metadata={"display_text": "Background process completed"},
    )
    _fold_completion(evt_b, waiting_a, id_b)
    waiting_ab = {
        "admission_id": "adm-2",
        "request_id": id_b,
        "payload": {
            "text": evt_b.text,
            "local_automation_v1": {
                "identity": id_b,
                "identities": evt_b.metadata["automation_identities"],
                "completion_bodies": evt_b.metadata["completion_bodies"],
                "owner": "sess-1",
                "route": "local:sess-1",
                "target": "sess-1",
                "display_text": evt_b.metadata["display_text"],
            },
        },
    }

    evt_c = MessageEvent(
        text=_mark_internal_notification(body_c),
        source=source,
        message_type=MessageType.TEXT,
        internal=True,
        metadata={"display_text": "Background process completed"},
    )
    _fold_completion(evt_c, waiting_ab, id_c)
    folded_abc = {
        "admission_id": "adm-3",
        "request_id": id_c,
        "payload": {
            "text": evt_c.text,
            "local_automation_v1": {
                "identity": id_c,
                "identities": evt_c.metadata["automation_identities"],
                "completion_bodies": evt_c.metadata["completion_bodies"],
                "owner": "sess-1",
                "route": "local:sess-1",
                "target": "sess-1",
                "display_text": evt_c.metadata["display_text"],
            },
        },
    }

    # Consume A and B (via wait_any), leaving C unconsumed -> mixed batch strips A & B, keeps only C
    reg._completion_consumed.update({"proc_a", "proc_b"})
    assert not completion_admission_all_consumed(folded_abc)
    skip, filtered = prune_consumed_process_completions(folded_abc)
    assert skip is False
    assert "C_OUT" in filtered["payload"]["text"]
    assert "A_OUT" not in filtered["payload"]["text"]
    assert "B_OUT" not in filtered["payload"]["text"]
    assert "3 background process results" not in filtered["payload"]["text"]
    assert filtered["payload"]["local_automation_v1"]["identities"] == [id_c]

    # Now consume C too -> all consumed, skip completely
    reg._completion_consumed.add("proc_c")
    assert completion_admission_all_consumed(folded_abc)
    skip_all, _ = prune_consumed_process_completions(folded_abc)
    assert skip_all is True

    # Non-completion admission (async_delegation) is never pruned
    deleg_row = {
        "admission_id": "adm-4",
        "request_id": json.dumps(["async_delegation", "deleg_123"], separators=(",", ":")),
        "payload": {
            "text": "[ASYNC DELEGATION COMPLETE]",
            "local_automation_v1": {
                "identity": json.dumps(["async_delegation", "deleg_123"], separators=(",", ":")),
            },
        },
    }
    assert not completion_admission_all_consumed(deleg_row)
    assert prune_consumed_process_completions(deleg_row) == (False, deleg_row)


@pytest.mark.asyncio
async def test_execute_admission_skips_fully_consumed_completion_without_running_turn(monkeypatch):
    """If a queued completion admission was already consumed via wait/wait_any/log, execute_admission
    must return immediately without invoking note_if_unviewed or running a duplicate agent turn."""
    import json
    import terminal_backends.process_registry as pr_module
    from gateway.session_ingress import execute_admission
    from terminal_backends.process_registry import ProcessRegistry

    reg = ProcessRegistry()
    reg._write_checkpoint = lambda *_a, **_k: None
    reg._completion_consumed.add("proc_already_read")
    monkeypatch.setattr(pr_module, "process_registry", reg)

    id_done = json.dumps(["completion", "proc_already_read", 123.0], separators=(",", ":"))
    row = {
        "admission_id": "adm-consumed",
        "request_id": id_done,
        "payload": {
            "text": "[IMPORTANT: Background process proc_already_read completed normally (exit code 0).]",
            "local_automation_v1": {
                "identity": id_done,
                "owner": "sess-1",
                "route": "local:sess-1",
                "target": "sess-1",
            },
        },
    }

    # Passing None for authority/ref proves execute_admission returns before touching session state or LLM.
    result = await execute_admission(None, None, row)
    assert result == ""
