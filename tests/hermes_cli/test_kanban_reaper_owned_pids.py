"""The kanban dispatcher reaps ONLY its own workers (campaign stack-energy-perf-2026-12).

``reap_worker_zombies`` used ``os.waitpid(-1, WNOHANG)``, which reaps ANY child of the gateway — an
MCP stdio server or a terminal subprocess — and attributes that exit to the kanban ledger. It now
``waitpid``s exactly the pids in ``_live_worker_procs`` (parked by ``_default_spawn`` on every
platform). These tests prove a foreign child is never reaped and the rate-limit sentinel still
decodes on POSIX.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd

pytestmark = pytest.mark.skipif(kb._IS_WINDOWS, reason="POSIX waitpid ledger")


def _exited_child(code: int) -> subprocess.Popen:
    """A child of THIS process that has exited but is not yet reaped (a zombie for its owner)."""
    import psutil

    proc = subprocess.Popen([sys.executable, "-c", f"raise SystemExit({code})"])
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            if psutil.Process(proc.pid).status() == psutil.STATUS_ZOMBIE:
                return proc
        except psutil.Error:  # pragma: no cover - process vanished
            return proc
        time.sleep(0.01)
    raise AssertionError("child never became a zombie")


def test_reaper_never_reaps_an_untracked_child(monkeypatch):
    monkeypatch.setattr(kbd, "_live_worker_procs", {})
    monkeypatch.setattr(kbd, "_recent_worker_exits", {})

    foreign = _exited_child(3)  # e.g. an MCP stdio child: NOT kanban's
    tracked = _exited_child(0)
    kbd._live_worker_procs[tracked.pid] = tracked
    try:
        assert kbd.reap_worker_zombies() == [tracked.pid]
        assert foreign.pid not in kbd._recent_worker_exits
        # The foreign zombie is still there for its real owner to reap.
        reaped_pid, _status = os.waitpid(foreign.pid, os.WNOHANG)
        assert reaped_pid == foreign.pid, "the reaper stole a foreign child's exit status"
    finally:
        for proc in (foreign, tracked):
            try:
                os.waitpid(proc.pid, os.WNOHANG)
            except ChildProcessError:
                pass
            proc.returncode = proc.returncode if proc.returncode is not None else 0


def test_reaper_never_calls_waitpid_minus_one(monkeypatch):
    monkeypatch.setattr(kbd, "_live_worker_procs", {})
    monkeypatch.setattr(kbd, "_recent_worker_exits", {})
    proc = _exited_child(0)
    kbd._live_worker_procs[proc.pid] = proc

    calls: list[int] = []
    real_waitpid = os.waitpid

    def spy(pid, options):
        calls.append(pid)
        return real_waitpid(pid, options)

    monkeypatch.setattr(kbd.os, "waitpid", spy)
    assert kbd.reap_worker_zombies() == [proc.pid]
    assert calls == [proc.pid], f"waitpid was asked to reap {calls}"


def test_reaper_classifies_the_rate_limit_sentinel(monkeypatch):
    monkeypatch.setattr(kbd, "_live_worker_procs", {})
    monkeypatch.setattr(kbd, "_recent_worker_exits", {})
    proc = _exited_child(kb.KANBAN_RATE_LIMIT_EXIT_CODE)
    kbd._live_worker_procs[proc.pid] = proc
    try:
        assert kbd.reap_worker_zombies() == [proc.pid]
        assert kbd._classify_worker_exit(proc.pid) == ("rate_limited", kb.KANBAN_RATE_LIMIT_EXIT_CODE)
    finally:
        proc.returncode = kb.KANBAN_RATE_LIMIT_EXIT_CODE


def test_reaper_forgets_a_pid_that_is_not_its_child(monkeypatch):
    """A recorded pid that is not (or no longer) this process's child is dropped, never reaped."""
    monkeypatch.setattr(kbd, "_live_worker_procs", {})
    monkeypatch.setattr(kbd, "_recent_worker_exits", {})

    orphan = subprocess.Popen([sys.executable, "-c", "pass"])
    orphan_pid = orphan.pid
    orphan.wait()
    orphan.returncode = 0
    # A pid that exists but is NOT our child (re-parented / already reaped by someone else).
    kbd._live_worker_procs[orphan_pid + 100000] = orphan
    assert kbd.reap_worker_zombies() == []
