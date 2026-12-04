"""The REPL worker's idle wait (report 07, R1).

``_tui_process_loop`` polled ``_pending_input`` at 10 Hz purely to run idle housekeeping, and
every consumer of that housekeeping is already internally gated (config watch 5 s, termios
drift 1 s, ``/loop`` 2 s, parked goal 5 s). A queue put still wakes the wait immediately, so a
1 s idle timeout cuts ~36k context switches/hour per idle session with no latency regression.
"""

from __future__ import annotations

import queue
import threading
import time

from hermes_cli.cli_tui_runtime_mixin import CLITuiRuntimeMixin


class _Repl(CLITuiRuntimeMixin):
    """Just enough of ``HermesCLI`` to drive ``_tui_process_loop``."""

    def __init__(self) -> None:
        self._pending_input: queue.Queue = queue.Queue()
        self._should_exit = False
        self._agent_running = False
        self.idle_ticks = 0
        self.processed: list[object] = []
        self.pet_syncs = 0

    def _tui_idle_tick(self) -> None:
        self.idle_ticks += 1

    def _tui_process_one_input(self, user_input) -> None:
        self.processed.append(user_input)
        self._should_exit = True

    def _pet_sync_anim(self) -> None:
        self.pet_syncs += 1

    def _sync_program_status(self) -> None:
        pass

    def _sync_program_resume(self) -> None:
        pass


def test_idle_input_timeout_is_one_second():
    """The 10 Hz spin is gone; one second is the documented idle cadence."""
    assert CLITuiRuntimeMixin._IDLE_INPUT_TIMEOUT == 1.0


def test_process_loop_wakes_immediately_on_queued_input(monkeypatch):
    from hermes_cli import gateway_queue

    monkeypatch.setattr(gateway_queue.OwnQueueHold, "begin", staticmethod(lambda cli, item: None))
    repl = _Repl()
    worker = threading.Thread(target=repl._tui_process_loop, daemon=True)
    worker.start()
    try:
        time.sleep(0.2)  # parked inside ``get(timeout=1.0)``
        assert repl.processed == []
        start = time.monotonic()
        repl._pending_input.put("hello")
        worker.join(timeout=1.0)
        elapsed = time.monotonic() - start
    finally:
        repl._should_exit = True
        worker.join(timeout=2.0)

    assert not worker.is_alive(), "REPL worker did not exit after processing its input"
    assert repl.processed == ["hello"]
    assert elapsed < 0.5, f"input waited {elapsed:.2f}s behind the idle timeout"
    assert repl.pet_syncs == 1, "a processed input must refresh the lazy pet state"


def test_idle_housekeeping_runs_about_once_a_second_not_ten_times():
    repl = _Repl()
    worker = threading.Thread(target=repl._tui_process_loop, daemon=True)
    worker.start()
    try:
        time.sleep(1.15)
        ticks = repl.idle_ticks
    finally:
        repl._should_exit = True
        worker.join(timeout=2.0)

    assert 1 <= ticks <= 3, f"expected ~1 idle tick/s, saw {ticks} in 1.15s"
    assert ticks != 0, "idle housekeeping never ran"


def test_idle_tick_still_drives_every_consumer():
    """All five housekeeping consumers keep their call site in ``_tui_idle_tick``."""
    calls: list[str] = []

    class _Tick(CLITuiRuntimeMixin):
        _config_sig = ("sig",)

        def _check_config_mcp_changes(self):
            calls.append("config")
            self._config_sig = ("sig",)

        def _check_termios_drift(self):
            calls.append("termios")

        def _drain_process_notifications(self, consumer):
            calls.append(f"notify:{consumer}")

        def _maybe_fire_loop_tick(self):
            calls.append("loop")

        def _maybe_resume_parked_goal(self):
            calls.append("goal")

        def _pet_sync_anim(self):
            calls.append("pet")

    _Tick()._tui_idle_tick()

    assert calls == ["config", "termios", "notify:cli-idle", "loop", "goal"]


def test_idle_tick_refreshes_the_pet_only_when_the_config_changed():
    calls: list[str] = []

    class _Tick(CLITuiRuntimeMixin):
        _config_sig = ("before",)

        def __init__(self, after):
            self._after = after

        def _check_config_mcp_changes(self):
            self._config_sig = self._after

        def _check_termios_drift(self):
            pass

        def _drain_process_notifications(self, consumer):
            pass

        def _maybe_fire_loop_tick(self):
            pass

        def _maybe_resume_parked_goal(self):
            pass

        def _pet_sync_anim(self):
            calls.append("pet")

    _Tick(("before",))._tui_idle_tick()
    assert calls == [], "an unchanged config must not re-resolve the pet every tick"

    _Tick(("after",))._tui_idle_tick()
    assert calls == ["pet"], "`/pet` (a config edit) must be picked up by the idle tick"
