"""Event-driven interrupt/yield wakeups: a blocked wait must never miss its release.

``register_wake_event`` publishes the waiter and reads the interrupt/yield flags in one critical
section, so every interleaving of "register" against "interrupt landed" is either seen at
registration or delivered by the signal. Unregistering must leave nothing behind: a leaked event
would keep a dead waiter registered for the life of the process.
"""

import threading

import pytest

from tools import context as interrupt


@pytest.fixture(autouse=True)
def _clean_interrupt_state():
    """Leave the module exactly as found: these tests poke process-global thread state."""
    with interrupt._lock:
        saved_interrupted = set(interrupt._interrupted_threads)
        saved_yield = set(interrupt._yield_threads)
        saved_reasons = dict(interrupt._interrupt_reasons)
        saved_events = {tid: set(evts) for tid, evts in interrupt._wake_events.items()}
        interrupt._interrupted_threads.clear()
        interrupt._yield_threads.clear()
        interrupt._interrupt_reasons.clear()
        interrupt._wake_events.clear()
    yield
    with interrupt._lock:
        interrupt._interrupted_threads.clear()
        interrupt._interrupted_threads.update(saved_interrupted)
        interrupt._yield_threads.clear()
        interrupt._yield_threads.update(saved_yield)
        interrupt._interrupt_reasons.clear()
        interrupt._interrupt_reasons.update(saved_reasons)
        interrupt._wake_events.clear()
        interrupt._wake_events.update(saved_events)


def test_register_after_interrupt_fires_immediately():
    """An interrupt that landed before the wait registered must not be slept through."""
    tid = threading.current_thread().ident
    interrupt.set_interrupt(True, tid)
    wake = threading.Event()

    interrupt.register_wake_event(wake, tid)

    assert wake.is_set(), "registration did not observe the already-set interrupt"


def test_register_before_interrupt_is_woken_by_the_signal():
    tid = threading.current_thread().ident
    wake = threading.Event()
    interrupt.register_wake_event(wake, tid)
    assert not wake.is_set()

    interrupt.set_interrupt(True, tid)

    assert wake.wait(2), "set_interrupt did not signal the registered event"


def test_request_yield_wakes_a_registered_waiter():
    tid = threading.current_thread().ident
    wake = threading.Event()
    interrupt.register_wake_event(wake, tid)

    interrupt.request_yield(tid)

    assert wake.wait(2), "request_yield did not signal the registered event"
    assert interrupt.consume_yield(tid) is True


def test_register_after_yield_fires_immediately():
    tid = threading.current_thread().ident
    interrupt.request_yield(tid)
    wake = threading.Event()

    interrupt.register_wake_event(wake, tid)

    assert wake.is_set(), "registration did not observe the pending yield"


def test_acting_for_tid_wakes_a_waiter_parked_on_another_thread():
    """``run_bounded_sync`` moves the wait onto a worker that acts FOR the tool thread: a /stop
    aimed at the tool thread must still wake it (see #94285)."""
    tool_tid = threading.get_ident() + 100_000
    parked, release, stopped = threading.Event(), threading.Event(), []

    def worker():
        token = interrupt.acting_for_tid.set(tool_tid)
        try:
            wake = threading.Event()
            interrupt.register_wake_event(wake, None)
            parked.set()
            stopped.append(wake.wait(5))
        finally:
            interrupt.acting_for_tid.reset(token)
            release.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        assert parked.wait(5)
        interrupt.set_interrupt(True, tool_tid)
        assert release.wait(5), "the acting-for waiter was never woken"
        assert stopped == [True]
    finally:
        thread.join(5)


def test_unregister_removes_every_registration():
    """No leftovers: the sweep must clear the event from each tid it was registered under."""
    wake = threading.Event()
    interrupt.register_wake_event(wake)
    assert interrupt._wake_events, "registration did not store the event"

    interrupt.unregister_wake_event(wake)

    assert interrupt._wake_events == {}, "unregister left a wake event registered"
    assert wake.wait(0.01) is False


def test_unregister_is_idempotent():
    wake = threading.Event()
    interrupt.register_wake_event(wake)

    interrupt.unregister_wake_event(wake)
    interrupt.unregister_wake_event(wake)  # a second sweep (fired event) must not raise

    assert interrupt._wake_events == {}


def test_register_signal_race_never_loses_the_wakeup():
    """Both orders of one register/signal pair must end with the event set."""
    tid = threading.current_thread().ident
    for index in range(100):
        wake = threading.Event()
        if index % 2:
            interrupt.register_wake_event(wake, tid)
            interrupt.set_interrupt(True, tid)
        else:
            interrupt.set_interrupt(True, tid)
            interrupt.register_wake_event(wake, tid)
        assert wake.is_set(), f"lost wakeup on iteration {index}"
        interrupt.unregister_wake_event(wake)
        interrupt.set_interrupt(False, tid)
    assert interrupt._wake_events == {}
