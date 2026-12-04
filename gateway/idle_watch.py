"""Zero-timer idle primitives shared by the gateway watchers (ADR-001, `stack-energy-perf-2026-12`).

Three seams, all stdlib-only and portable (Darwin / FreeBSD / Linux / Windows):

* :func:`wait_for_stop_or_interval` — one timer per wait instead of ``interval`` one-second timers.
  ``signal_stop`` wakes every parked waiter immediately, so shutdown latency is unchanged.
* :class:`DirMarkerWatch` — a ``kqueue`` ``EVFILT_VNODE`` watch on a marker file's directory
  (Darwin / FreeBSD), so an idle marker poll arms no timer at all: the thread blocks in the kernel
  until an entry is created, replaced or removed. Without ``kqueue`` the caller keeps its own coarse
  interval (``start()`` returns False and no thread exists).
* :class:`StatFingerprintGate` — gate repeated SQLite reads on ``(mtime_ns, size, ino)`` of the
  owning database and its ``-wal``. An unchanged database after a pass that found nothing costs a
  few ``stat`` calls instead of a query and a connection checkout; any stat failure, any change, a
  pass that found work, or the conservative safety interval runs the real query.

Every gate fails OPEN: "cannot prove the database is unchanged" is never read as "idle".
"""

from __future__ import annotations

import asyncio
import logging
import os
import select
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Tuple

logger = logging.getLogger("gateway.run")

# Safety re-check behind the stat gate: coarse enough to be free, bounded enough that a missed stat
# granularity (coarse filesystem timestamps, a writer that rewrites in place) cannot strand a row.
DEFAULT_SAFETY_INTERVAL_S = 300.0


# ---------------------------------------------------------------------------
# Stop-event waits: one timer per interval
# ---------------------------------------------------------------------------


def runner_stop_event(runner: Any) -> asyncio.Event:
    """The runner's shutdown event, created lazily (bare test runners skip ``__init__``)."""
    event = runner.__dict__.get("_idle_stop_event")
    if not isinstance(event, asyncio.Event):
        event = asyncio.Event()
        runner.__dict__["_idle_stop_event"] = event
    return event


def runner_thread_stop_event(runner: Any) -> threading.Event:
    """The ``threading`` twin of :func:`runner_stop_event`, for watcher threads."""
    event = runner.__dict__.get("_idle_stop_thread_event")
    if not isinstance(event, threading.Event):
        event = threading.Event()
        runner.__dict__["_idle_stop_thread_event"] = event
    return event


def reset_stop_events(runner: Any) -> None:
    """Give *runner* fresh stop events (a restart reuses the instance)."""
    runner.__dict__["_idle_stop_event"] = asyncio.Event()
    runner.__dict__["_idle_stop_thread_event"] = threading.Event()


def signal_stop(runner: Any) -> None:
    """Wake every parked watcher now. Call from the event-loop thread (``stop()`` does)."""
    # Create-if-missing: a watcher that starts after stop() must still see the stop set.
    runner_stop_event(runner).set()
    runner_thread_stop_event(runner).set()


async def wait_for_stop_or_interval(runner: Any, interval: float, *wake_events: asyncio.Event) -> bool:
    """Block up to *interval* seconds, returning early when the runner stops or *wake_events* fire.

    Exactly one timer is armed for the whole wait (the old ``asyncio.sleep(1)`` slicers armed one
    per second), and ``stop`` latency is unchanged: :func:`signal_stop` resolves the wait at once.
    Returns True when the runner's stop event is set.
    """
    stop = runner_stop_event(runner)
    if stop.is_set():
        return True
    if any(event.is_set() for event in wake_events):
        return False
    waiters: list[asyncio.Future] = [asyncio.ensure_future(stop.wait())]
    waiters.extend(asyncio.ensure_future(event.wait()) for event in wake_events)
    # A zero interval stays a yield point (``asyncio.sleep(0)``), never a busy loop.
    waiters.append(asyncio.ensure_future(asyncio.sleep(max(0.0, float(interval)))))
    try:
        await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for waiter in waiters:
            if not waiter.done():
                waiter.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)
    return stop.is_set()


# ---------------------------------------------------------------------------
# Directory watch (kqueue EVFILT_VNODE) for one marker file
# ---------------------------------------------------------------------------


def kqueue_available() -> bool:
    """True when this host exposes the ``kqueue`` vnode filter (Darwin, FreeBSD)."""
    return hasattr(select, "kqueue") and hasattr(select, "KQ_FILTER_VNODE")


def _open_watch_dir(directory: Path) -> int:
    """Open *directory* for watching: ``O_EVTONLY`` on Darwin (never blocks a busy volume's teardown),
    ``O_RDONLY`` elsewhere (FreeBSD has no ``O_EVTONLY``)."""
    return os.open(str(directory), getattr(os, "O_EVTONLY", 0) or os.O_RDONLY)


class DirMarkerWatch:
    """Wake *on_change* (on a watcher thread) when entries in *directory* move.

    The callback must be cheap and thread-safe — normally ``loop.call_soon_threadsafe(event.set)``.
    The watch also fires once per *safety_interval* so a missed vnode notification still re-checks
    the marker, and it retries when the directory does not exist yet.
    """

    def __init__(self, directory: Any, on_change: Callable[[], None], *, safety_interval: float = 30.0):
        self.directory = Path(directory)
        self.safety_interval = max(1.0, float(safety_interval))
        self._on_change = on_change
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        """Arm the watch. False when the host has no kqueue (the caller polls on its own interval)."""
        if not kqueue_available():
            return False
        self._thread = threading.Thread(target=self._run, name="hermes-dir-watch", daemon=True)
        self._thread.start()
        return True

    def stop(self, *, join_timeout: float = 0.2) -> None:
        """Stop watching. Idempotent; the thread is a daemon and ends within one safety interval."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(join_timeout)

    def _notify(self) -> None:
        if self._stop.is_set():
            return
        try:
            self._on_change()
        except Exception:  # health: allow BLE001 -- one failed wake must not end the watch
            logger.debug("directory-watch callback failed", exc_info=True)

    def _run(self) -> None:  # pragma: no cover - exercised through start()/stop()
        kqueue_fd = -1
        kq = None
        fflags = (select.KQ_NOTE_WRITE | select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME
                  | getattr(select, "KQ_NOTE_REVOKE", 0))
        try:
            kq = select.kqueue()
            while not self._stop.is_set():
                if kqueue_fd < 0:
                    try:
                        kqueue_fd = _open_watch_dir(self.directory)
                    except OSError:
                        self._stop.wait(self.safety_interval)
                        self._notify()
                        continue
                    try:
                        kq.control([select.kevent(
                            kqueue_fd, filter=select.KQ_FILTER_VNODE,
                            flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR, fflags=fflags)], 0, 0)
                    except OSError:
                        os.close(kqueue_fd)
                        kqueue_fd = -1
                        self._stop.wait(self.safety_interval)
                        continue
                try:
                    # timeout == safety interval: an event wakes us, otherwise re-check the marker.
                    kq.control(None, 16, self.safety_interval)
                except OSError:  # directory replaced: reopen on the next pass
                    try:
                        os.close(kqueue_fd)
                    except OSError:
                        pass
                    kqueue_fd = -1
                    continue
                self._notify()
        except Exception:  # health: allow BLE001 -- a broken watch simply stops notifying early
            logger.debug("directory watch ended", exc_info=True)
        finally:
            if kqueue_fd >= 0:
                try:
                    os.close(kqueue_fd)
                except OSError:
                    pass
            if kq is not None:
                try:
                    kq.close()
                except Exception:  # health: allow BLE001
                    pass


# ---------------------------------------------------------------------------
# Stat fingerprints: skip an unchanged database's SQLite work
# ---------------------------------------------------------------------------

# A non-existent file is a *state*, not a failure: its appearance is a change that runs the query.
_MISSING: tuple[Any, ...] = ("absent",)
# Any other stat failure ("cannot prove unchanged") always runs the query.
_UNKNOWN: tuple[Any, ...] = ("unknown",)


def stat_signature(path: Any) -> tuple[Any, ...]:
    """``(mtime_ns, size, ino)`` for *path*: ``("absent",)`` when missing, ``("unknown",)`` on any
    other stat failure (a replaced file also moves ``ino``)."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return _MISSING
    except OSError:
        return _UNKNOWN
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def path_present(path: Any) -> bool:
    """True unless the path definitely does not exist (an unstattable path stays "present", so the
    caller fails open toward reading it)."""
    return stat_signature(path) != _MISSING


def sqlite_fingerprint(paths: Iterable[Any]) -> tuple[tuple[Any, ...], ...]:
    """Fingerprint of a database plus its sidecars (pass ``db`` and ``db-wal``)."""
    return tuple(stat_signature(path) for path in paths)


def sqlite_db_paths(db_path: Any) -> tuple[Path, Path]:
    """``(db, db-wal)`` for *db_path*."""
    path = Path(db_path)
    return path, path.with_name(f"{path.name}-wal")


class StatFingerprintGate:
    """Decide whether an idle poller must run its real database query.

    Usage::

        gate = db_change_gate("handoff:/home", db_path)
        if not gate.due():          # unchanged since an EMPTY pass, inside the safety window
            continue                # no connection, no query
        found = await query()
        gate.record(had_work=bool(found))

    The fingerprint is taken *before* the query, so a write that lands while the pass runs moves it
    and the next pass queries. ``due()`` is True on the first call, after any pass that found work,
    on any change, whenever the database (or its ``-wal``) is missing or unstattable, and every
    ``safety_interval`` seconds.
    """

    def __init__(self, paths: Callable[[], Sequence[Any]], *, required: Optional[Callable[[], Sequence[Any]]] = None,
                 safety_interval: float = DEFAULT_SAFETY_INTERVAL_S):
        self._paths = paths
        # The files whose ABSENCE is a stat failure (the owning database). A ``-wal`` sidecar is
        # optional: it does not exist between checkpoints, and its appearance still moves the
        # fingerprint.
        self._required = required if required is not None else paths
        self.safety_interval = float(safety_interval)
        self._lock = threading.Lock()
        self._pending: Optional[tuple[tuple[Any, ...], ...]] = None
        self._last: Optional[tuple[tuple[Any, ...], ...]] = None
        self._checked_at = 0.0
        self._had_work = True

    def snapshot(self) -> tuple[tuple[Any, ...], ...]:
        return sqlite_fingerprint(self._paths())

    def _must_query(self) -> bool:
        """True when a required file is missing or unstattable (never read as "unchanged")."""
        return any(sig == _UNKNOWN or sig == _MISSING for sig in sqlite_fingerprint(self._required()))

    def due(self) -> bool:
        with self._lock:
            self._pending = self.snapshot()
            if self._last is None or self._had_work:
                return True
            # Fail OPEN: a database that is not there / cannot be stat'ed is "cannot prove
            # unchanged", never "idle". An unstattable sidecar forces the query too.
            if self._must_query() or any(sig == _UNKNOWN for sig in self._pending):
                return True
            if self._pending != self._last:
                return True
            return (time.monotonic() - self._checked_at) >= self.safety_interval

    def record(self, *, had_work: bool) -> None:
        """Remember the fingerprint taken by the last :meth:`due` and whether the pass found work."""
        with self._lock:
            self._last = self._pending if self._pending is not None else self.snapshot()
            self._checked_at = time.monotonic()
            self._had_work = bool(had_work)

    def reset(self) -> None:
        with self._lock:
            self._last = None
            self._pending = None
            self._checked_at = 0.0
            self._had_work = True


_gates: dict[str, StatFingerprintGate] = {}
_gates_lock = threading.Lock()


def db_change_gate(key: str, *db_paths: Any, safety_interval: float = DEFAULT_SAFETY_INTERVAL_S) -> StatFingerprintGate:
    """The process-wide gate for *key* watching ``(db, db-wal)`` of each path in *db_paths*.

    One gate per logical poller, so every tick (whatever thread runs it) shares the last empty pass.
    """
    paths = tuple(path for db in db_paths for path in sqlite_db_paths(db))
    databases = tuple(Path(db) for db in db_paths)
    with _gates_lock:
        gate = _gates.get(key)
        if gate is None:
            gate = StatFingerprintGate(lambda: paths, required=lambda: databases, safety_interval=safety_interval)
            _gates[key] = gate
        return gate


def reset_gates() -> None:
    """Drop every registered gate (tests only)."""
    with _gates_lock:
        _gates.clear()
