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
