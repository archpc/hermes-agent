"""Dependency state of a deleted checkout is reclaimed; state anything live could still read, or
whose checkout this process merely cannot see, is kept (``pm/install_states.py``)."""

from __future__ import annotations

import os
import subprocess
import time

import pm.environments
import pytest
from hermes_cli.worktree_ops import _prune_stale_worktrees
from pm.filesystem import lock_fd
from pm.install_states import collect_orphan_install_states, orphan_install_states


def _state(installs, key, project_root):
    state = installs / key
    (state / "inputs").mkdir(parents=True)
    (state / "inputs" / ".project-root").write_text(str(project_root), encoding="utf-8")
    (state / "environments" / "gen" / "venv").mkdir(parents=True)
    return state


def test_startup_prune_reclaims_only_provably_deleted_checkouts(tmp_path, monkeypatch):
    installs = tmp_path / "home" / "installs"
    repo = tmp_path / "repo"
    (repo / ".worktrees").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    live_root = tmp_path / "home" / "hermes-agent"
    live_root.mkdir(parents=True)
    live = _state(installs, "aaaa", live_root)
    gone_scratch = _state(installs, "bbbb", tmp_path / "home" / "cache" / "scratch" / "clone")
    gone_worktree = _state(installs, "cccc", repo / ".worktrees" / "removed-by-hand")
    # Pre-record state (no .project-root) has no evidence either way: never touched.
    unknown = installs / "dddd"
    (unknown / "environments").mkdir(parents=True)
    # A data root shared across a mount boundary records checkouts this process cannot see:
    # a host install from inside a container, a container install from the host.
    host_install = _state(installs, "eeee", tmp_path / "other-host-home" / ".hermes" / "hermes-agent")
    container_install = _state(installs, "ffff", tmp_path / "opt-hermes")

    assert orphan_install_states(installs) == [gone_scratch, gone_worktree]
    monkeypatch.setattr(pm.environments, "installs_root", lambda: installs)
    # No tree under .worktrees/ is old enough to prune: the reclaim must still run.
    _prune_stale_worktrees(str(repo))
    assert not gone_scratch.exists() and not gone_worktree.exists()
    assert all(p.is_dir() for p in (live, unknown, host_install, container_install))


def test_held_orphan_is_kept(tmp_path):
    installs = tmp_path / "installs"
    locked = _state(installs, "dddd", tmp_path / "gone-a")
    leased = _state(installs, "eeee", tmp_path / "gone-b")
    runtime = _state(installs, "ffff", tmp_path / "gone-c")

    fds = [os.open(locked / ".install.lock", os.O_CREAT | os.O_RDWR, 0o600)]
    for lease_dir in (leased / "environments" / "gen" / ".leases",
                      runtime / "pm-runtime" / "generations" / "gen" / ".leases"):
        lease_dir.mkdir(parents=True)
        fds.append(os.open(lease_dir / "reader", os.O_CREAT | os.O_RDWR, 0o600))
    assert all(lock_fd(fd, wait=False) for fd in fds)
    try:
        assert collect_orphan_install_states(installs) == []
        assert locked.is_dir() and leased.is_dir() and runtime.is_dir()
    finally:
        for fd in fds:
            os.close(fd)
    # Locks released (owner exited): all are reclaimed on the next pass.
    assert sorted(p.name for p in collect_orphan_install_states(installs)) == ["dddd", "eeee", "ffff"]


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root ignores directory modes")
def test_partly_removed_orphan_keeps_its_record_until_retried(tmp_path):
    installs = tmp_path / "installs"
    state = _state(installs, "aaaa", tmp_path / "gone")
    stuck = state / "environments" / "gen" / "venv"
    (stuck / "pyvenv.cfg").write_text("", encoding="utf-8")
    stuck.chmod(0o500)  # its entries cannot be unlinked: the removal stops part-way
    try:
        assert collect_orphan_install_states(installs) == []
        assert orphan_install_states(installs) == [state]
    finally:
        stuck.chmod(0o700)
    assert collect_orphan_install_states(installs) == [state] and not state.exists()


def test_unprovable_missing_checkout_is_reclaimed_once_unused_past_retention(tmp_path):
    installs = tmp_path / "home" / "installs"
    present_root = tmp_path / "review" / "present"
    present_root.mkdir(parents=True)
    fresh = _state(installs, "aaaa", tmp_path / "review" / "fresh")
    idle = _state(installs, "bbbb", tmp_path / "review" / "idle")
    leased = _state(installs, "cccc", tmp_path / "review" / "leased")
    present = _state(installs, "dddd", present_root)
    lease_dir = leased / "environments" / "gen" / ".leases"
    lease_dir.mkdir()
    fd = os.open(lease_dir / "reader", os.O_CREAT | os.O_RDWR, 0o600)
    assert lock_fd(fd, wait=False)
    month_ago = time.time() - 30 * 86400
    for state in (idle, leased, present):
        for path in sorted(state.rglob("*"), reverse=True) + [state]:
            os.utime(path, (month_ago, month_ago), follow_symlinks=False)
    try:
        assert collect_orphan_install_states(installs) == [idle]
    finally:
        os.close(fd)
    assert all(p.is_dir() for p in (fresh, leased, present)) and not idle.exists()


@pytest.mark.parametrize(("days", "reclaimed"), [(0, False), (1, True), (None, False)])
def test_retention_days_from_config_yaml_decides_reclaim(tmp_path, days, reclaimed):
    """0 keeps an unprovable state forever; a custom value moves the cutoff (2 days idle: kept
    under the 14-day default, reclaimed under 1)."""
    if days is not None:
        (tmp_path / "home").mkdir()
        (tmp_path / "home" / "config.yaml").write_text(
            f"worktrees:\n  install_state_retention_days: {days}\n", encoding="utf-8")
    installs = tmp_path / "home" / "installs"
    state = _state(installs, "aaaa", tmp_path / "review" / "gone")
    two_days_ago = time.time() - 2 * 86400
    for path in sorted(state.rglob("*"), reverse=True) + [state]:
        os.utime(path, (two_days_ago, two_days_ago), follow_symlinks=False)
    assert (collect_orphan_install_states(installs) == [state]) is reclaimed
    assert state.exists() is not reclaimed


def _age(state, days):
    then = time.time() - days * 86400
    for path in sorted(state.rglob("*"), reverse=True) + [state]:
        os.utime(path, (then, then), follow_symlinks=False)


@pytest.mark.parametrize(("root_days", "profile_days", "reclaimed"), [(0, None, False), (None, 0, True)])
def test_retention_comes_from_the_store_owner_not_the_active_profile(tmp_path, root_days, profile_days, reclaimed):
    """Every profile of a root shares ``<root>/installs``: the root's setting decides for all of
    them, whichever profile runs the collection."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    root = tmp_path / ".hermes"
    named = root / "profiles" / "work"
    named.mkdir(parents=True)
    for home, days in ((root, root_days), (named, profile_days)):
        if days is not None:
            (home / "config.yaml").write_text(
                f"worktrees:\n  install_state_retention_days: {days}\n", encoding="utf-8")
    token = set_hermes_home_override(named)
    try:
        installs = pm.environments.installs_root()
        assert installs == root / "installs"
        state = _state(installs, "aaaa", tmp_path / "unmounted" / "checkout")
        _age(state, 30)
        assert (collect_orphan_install_states(installs) == [state]) is reclaimed
    finally:
        reset_hermes_home_override(token)
    assert state.exists() is not reclaimed


def test_symlinked_installs_reads_retention_from_the_home_not_the_link_target(tmp_path):
    """``installs/`` moved to another disk via a symlink: the opt-out in the home's config still
    applies, and the link target's parent is not turned into a Hermes home."""
    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("worktrees:\n  install_state_retention_days: 0\n", encoding="utf-8")
    target = tmp_path / "bigdisk" / "installs"
    target.mkdir(parents=True)
    (root / "installs").symlink_to(target, target_is_directory=True)
    state = _state(root / "installs", "aaaa", tmp_path / "unmounted" / "checkout")
    _age(state, 30)
    assert collect_orphan_install_states(root / "installs") == []
    assert state.exists() and sorted(p.name for p in target.parent.iterdir()) == ["installs"]


def test_state_used_while_another_orphan_is_removed_is_kept(tmp_path, monkeypatch):
    """Candidates are listed before any removal starts; a state launched (lease taken and
    released) while an earlier, large orphan is still being removed is back in use."""
    import pm.install_states
    from hermes_cli.runtime_state import lease_directory

    installs = tmp_path / "home" / "installs"
    deleted = _state(installs, "aaaa", tmp_path / "home" / "cache" / "scratch" / "gone")
    used = _state(installs, "bbbb", tmp_path / "unmounted" / "checkout")
    (used / "environments" / "gen" / ".lease-managed").touch()
    _age(used, 30)
    rmtree = pm.install_states.shutil.rmtree

    def remove_then_launch(path, *args, **kwargs):
        if path == deleted / "environments":
            release = lease_directory(used / "environments" / "gen")
            release()
        return rmtree(path, *args, **kwargs)

    monkeypatch.setattr(pm.install_states.shutil, "rmtree", remove_then_launch)
    assert collect_orphan_install_states(installs) == [deleted]
    assert (used / "environments" / "gen" / "venv").is_dir()


def test_idle_gc_reclaims_7d_non_primary_keeps_primary_fresh_and_leased(tmp_path):
    """Idle GC removes non-primary states unused >7d, protects primary/fresh/locked/leased states,
    and leaves source checkouts + lockfiles intact for on-demand recreation."""
    from pm.install_states import collect_idle_install_states, idle_install_states

    home = tmp_path / "home"
    installs = home / "installs"
    primary_root = home / "hermes-agent"
    primary_root.mkdir(parents=True)
    primary = _state(installs, pm.environments.install_key(primary_root), primary_root)

    fresh_root = tmp_path / "code" / "fresh"
    fresh_root.mkdir(parents=True)
    fresh = _state(installs, "fresh111", fresh_root)

    idle_root = tmp_path / "code" / "idle"
    idle_root.mkdir(parents=True)
    (idle_root / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    idle = _state(installs, pm.environments.install_key(idle_root), idle_root)

    leased_root = tmp_path / "code" / "leased"
    leased_root.mkdir(parents=True)
    leased = _state(installs, "leased22", leased_root)
    lease_dir = leased / "environments" / "gen" / ".leases"
    lease_dir.mkdir()
    fd = os.open(lease_dir / "reader", os.O_CREAT | os.O_RDWR, 0o600)
    assert lock_fd(fd, wait=False)

    locked_root = tmp_path / "code" / "locked"
    locked_root.mkdir(parents=True)
    locked = _state(installs, "locked33", locked_root)
    lock_handle = os.open(locked / ".install.lock", os.O_CREAT | os.O_RDWR, 0o600)
    assert lock_fd(lock_handle, wait=False)

    for s in (primary, idle, leased, locked):
        _age(s, 8)
    _age(fresh, 3)

    try:
        assert idle_install_states(installs) == [idle, leased, locked]
        reclaimed = collect_idle_install_states(installs)
        assert reclaimed == [idle]
    finally:
        os.close(fd)
        os.close(lock_handle)

    assert not idle.exists()
    assert primary.is_dir() and fresh.is_dir() and leased.is_dir() and locked.is_dir()
    # Checkout and lockfile are preserved and install_state_dir recreates on demand.
    assert (idle_root / "uv.lock").is_file()
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(home)
    try:
        recreated = pm.environments.install_state_dir(idle_root)
        recreated.mkdir(parents=True, exist_ok=True)
        assert recreated == idle and recreated.is_dir()
    finally:
        reset_hermes_home_override(token)


def test_idle_gc_respects_config_opt_out_and_24h_throttle(tmp_path):
    """``idle_install_retention_days: 0`` disables idle GC; ``run_install_state_gc`` throttles."""
    from pm.install_states import collect_idle_install_states, run_install_state_gc

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("worktrees:\n  idle_install_retention_days: 0\n", encoding="utf-8")
    installs = home / "installs"
    wt = tmp_path / "code" / "wt"
    wt.mkdir(parents=True)
    state = _state(installs, "idle0000", wt)
    _age(state, 30)

    assert collect_idle_install_states(installs) == []
    assert state.is_dir()

    (home / "config.yaml").write_text("worktrees:\n  idle_install_retention_days: 7\n", encoding="utf-8")
    first = run_install_state_gc(installs, min_interval_hours=24)
    assert first == {"skipped": False, "orphans": 0, "idle": 1}
    assert not state.exists()
    second = run_install_state_gc(installs, min_interval_hours=24)
    assert second["skipped"] is True


def test_idle_gc_symlinked_installs_respects_home_config_and_primary_checkout(tmp_path):
    """Symlinked installs/ must read idle retention config and primary checkout path from installs.parent, not target.parent."""
    from pm.install_states import collect_idle_install_states

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("worktrees:\n  idle_install_retention_days: 0\n", encoding="utf-8")
    primary_root = home / "hermes-agent"
    primary_root.mkdir()
    wt_root = tmp_path / "code" / "wt"
    wt_root.mkdir(parents=True)

    target = tmp_path / "bigdisk" / "installs"
    target.mkdir(parents=True)
    installs = home / "installs"
    installs.symlink_to(target, target_is_directory=True)

    primary = _state(installs, pm.environments.install_key(primary_root), primary_root)
    wt = _state(installs, pm.environments.install_key(wt_root), wt_root)
    _age(primary, 10)
    _age(wt, 10)

    # Opt-out in home/config.yaml must keep both.
    assert collect_idle_install_states(installs) == []
    assert primary.is_dir() and wt.is_dir()

    # With idle GC enabled, home/hermes-agent must still be protected as primary.
    (home / "config.yaml").write_text("worktrees:\n  idle_install_retention_days: 7\n", encoding="utf-8")
    assert collect_idle_install_states(installs) == [wt]
    assert primary.is_dir() and not wt.exists()


def test_idle_gc_markerless_state_not_invalidated_by_lock_creation(tmp_path):
    """A markerless idle state relying on state.lstat().st_mtime must not self-invalidate when GC acquires its lock."""
    from pm.install_states import collect_idle_install_states, idle_install_states

    installs = tmp_path / "home" / "installs"
    state = installs / "nolock01"
    (state / "environments" / "gen" / "venv").mkdir(parents=True)
    _age(state, 10)

    assert idle_install_states(installs, retention_days=7) == [state]
    assert collect_idle_install_states(installs, retention_days=7) == [state]
    assert not state.exists()


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root ignores directory modes")
def test_idle_gc_interrupted_removal_recovers_on_retry(tmp_path):
    """Interrupted two-phase removal preserves provenance, recovers immediately once unblocked,
    and cancels reclamation if newer user activity occurs after the interruption."""
    from pm.install_states import collect_idle_install_states, _mark_reclaiming

    installs = tmp_path / "home" / "installs"

    # Case 1: phase 1 interrupted on state with facts.json and no inputs/.
    state_no_inputs = installs / "phase1b"
    (state_no_inputs / "environments" / "gen" / "venv").mkdir(parents=True)
    (state_no_inputs / "facts.json").write_text("{}", encoding="utf-8")
    stuck_env = state_no_inputs / "environments" / "gen" / "venv"
    (stuck_env / "pyvenv.cfg").write_text("", encoding="utf-8")
    _age(state_no_inputs, 10)
    stuck_env.chmod(0o500)
    try:
        assert collect_idle_install_states(installs, retention_days=7) == []
    finally:
        stuck_env.chmod(0o700)
    assert collect_idle_install_states(installs, retention_days=7) == [state_no_inputs]
    assert not state_no_inputs.exists()

    # Case 2: phase 2 interrupted inside inputs/ preserves .project-root until emptied.
    wt = tmp_path / "code" / "wt_phase2"
    wt.mkdir(parents=True)
    state_phase2 = _state(installs, "phase2c", wt)
    stuck_inputs = state_phase2 / "inputs" / "sub"
    stuck_inputs.mkdir()
    (stuck_inputs / "stamp").write_text("", encoding="utf-8")
    _age(state_phase2, 10)
    stuck_inputs.chmod(0o500)
    try:
        assert collect_idle_install_states(installs, retention_days=7) == []
        assert (state_phase2 / "inputs" / ".project-root").is_file()
    finally:
        stuck_inputs.chmod(0o700)
    assert collect_idle_install_states(installs, retention_days=7) == [state_phase2]
    assert not state_phase2.exists()

    # Case 3: process interrupted after inputs/ removed, before state.rmdir().
    empty_leftover = installs / "phase3d"
    empty_leftover.mkdir(parents=True)
    _mark_reclaiming(empty_leftover)
    assert collect_idle_install_states(installs, retention_days=7) == [empty_leftover]
    assert not empty_leftover.exists()

    # Case 4: newer user activity after an interrupted removal cancels reclamation.
    wt_reused = tmp_path / "code" / "wt_reused"
    wt_reused.mkdir(parents=True)
    reused = _state(installs, "reused01", wt_reused)
    _age(reused, 10)
    _mark_reclaiming(reused)
    future_ns = time.time_ns() + 10_000_000
    (reused / "facts.json").write_text("{}", encoding="utf-8")
    os.utime(reused / "facts.json", ns=(future_ns, future_ns))
    assert collect_idle_install_states(installs, retention_days=7) == []
    assert reused.is_dir()


def test_idle_gc_respects_testenv_activity_and_sublocks(tmp_path):
    """Idle GC keeps states with fresh test-environment/active.json (even unlocked),
    held test-environment/.install.lock, or held pm-runtime/.prepare.lock."""
    from pm.install_states import collect_idle_install_states

    installs = tmp_path / "home" / "installs"

    # Fresh test-environment/active.json with no locks held.
    wt_fresh_te = tmp_path / "code" / "wt_fresh_te"
    wt_fresh_te.mkdir(parents=True)
    state_fresh_te = _state(installs, "tefresh1", wt_fresh_te)
    _age(state_fresh_te, 10)
    te_fresh = state_fresh_te / "test-environment"
    te_fresh.mkdir()
    (te_fresh / "active.json").write_text('{"generation": "gen-1"}', encoding="utf-8")

    # Aged test-environment with .install.lock held.
    wt_locked_te = tmp_path / "code" / "wt_locked_te"
    wt_locked_te.mkdir(parents=True)
    state_locked_te = _state(installs, "telock01", wt_locked_te)
    te_locked = state_locked_te / "test-environment"
    te_locked.mkdir()
    (te_locked / "active.json").write_text('{"generation": "gen-1"}', encoding="utf-8")
    fd_te = os.open(te_locked / ".install.lock", os.O_CREAT | os.O_RDWR, 0o600)
    assert lock_fd(fd_te, wait=False)
    _age(state_locked_te, 10)

    # Aged pm-runtime with .prepare.lock held.
    wt_rt = tmp_path / "code" / "wt_rt"
    wt_rt.mkdir(parents=True)
    state_rt = _state(installs, "pmrt0001", wt_rt)
    rt = state_rt / "pm-runtime"
    rt.mkdir()
    fd_rt = os.open(rt / ".prepare.lock", os.O_CREAT | os.O_RDWR, 0o600)
    assert lock_fd(fd_rt, wait=False)
    _age(state_rt, 10)

    try:
        assert collect_idle_install_states(installs, retention_days=7) == []
        assert state_fresh_te.is_dir() and state_locked_te.is_dir() and state_rt.is_dir()
    finally:
        os.close(fd_te)
        os.close(fd_rt)


def test_idle_gc_concurrent_manual_and_gateway_does_not_leak_lock_dir(tmp_path, monkeypatch):
    """Concurrent manual and gateway GC racing at state.rmdir() serialize via the external
    lifetime lock: exactly one collector removes the state and no .install.lock dir leaks."""
    import threading
    from pathlib import Path
    import pm.install_states as gc
    from pm.filesystem import install_state_lock_path

    installs = tmp_path / "home" / "installs"
    wt = tmp_path / "code" / "wt_race"
    wt.mkdir(parents=True)
    state = _state(installs, "race0001", wt)
    _age(state, 10)

    orig_rmdir = Path.rmdir
    at_rmdir = threading.Event()
    peer_done = threading.Event()
    peer_result: list[dict] = []

    def gateway_peer():
        assert at_rmdir.wait(15)
        peer_result.append(gc.run_install_state_gc(installs, min_interval_hours=24))
        peer_done.set()

    t = threading.Thread(target=gateway_peer, daemon=True)
    t.start()

    def barrier_rmdir(self):
        if self == state:
            at_rmdir.set()
            assert peer_done.wait(15)
        return orig_rmdir(self)

    monkeypatch.setattr(Path, "rmdir", barrier_rmdir)
    try:
        manual_removed = gc.collect_idle_install_states(installs, retention_days=7)
    finally:
        at_rmdir.set()
        t.join(15)

    assert manual_removed == [state]
    assert peer_result == [{"skipped": False, "orphans": 0, "idle": 0}]
    assert not state.exists()
    assert install_state_lock_path(state).is_file()


def test_orphan_gc_concurrent_collectors_serialize_cleanly(tmp_path, monkeypatch):
    """Two concurrent orphan collectors racing at state.rmdir() do not leak an empty state dir."""
    import threading
    from pathlib import Path
    import pm.install_states as gc

    installs = tmp_path / "home" / "installs"
    state = _state(installs, "orprace1", tmp_path / "home" / "cache" / "scratch" / "gone")

    orig_rmdir = Path.rmdir
    at_rmdir = threading.Event()
    peer_done = threading.Event()
    peer_removed: list[list[Path]] = []

    def peer():
        assert at_rmdir.wait(15)
        peer_removed.append(gc.collect_orphan_install_states(installs))
        peer_done.set()

    t = threading.Thread(target=peer, daemon=True)
    t.start()

    def barrier_rmdir(self):
        if self == state:
            at_rmdir.set()
            assert peer_done.wait(15)
        return orig_rmdir(self)

    monkeypatch.setattr(Path, "rmdir", barrier_rmdir)
    try:
        first_removed = gc.collect_orphan_install_states(installs)
    finally:
        at_rmdir.set()
        t.join(15)

    assert first_removed == [state]
    assert peer_removed == [[]]
    assert not state.exists()


@pytest.mark.parametrize("target_kind", ["environments", "pm-runtime"])
def test_runtime_lease_acquisition_serializes_against_gc_both_orders(tmp_path, monkeypatch, target_kind):
    """Deterministic barrier test for lease_directory vs idle GC in both acquisition orders:
    (1) lease acquires shared lifetime lock first -> GC skips; (2) GC acquires exclusive
    lifetime lock first -> GC deletes cleanly and waiting lease sees .lease-managed gone."""
    import threading
    import pm.install_states as gc
    from hermes_cli import runtime_state

    installs = tmp_path / "home" / "installs"

    # Order 1: lease_directory holds shared lifetime lock before GC tries to collect.
    wt1 = tmp_path / "code" / "wt_lease_first"
    wt1.mkdir(parents=True)
    state1 = _state(installs, "lease1st", wt1)
    gen1 = (
        state1 / "environments" / "gen"
        if target_kind == "environments"
        else state1 / "pm-runtime" / "generations" / "gen"
    )
    gen1.mkdir(parents=True, exist_ok=True)
    (gen1 / ".lease-managed").touch()
    _age(state1, 10)

    lease_in_lock = threading.Event()
    gc_tried = threading.Event()
    real_prune = runtime_state._prune_unlocked_leases
    releases: list = []

    def gated_prune(leases_dir):
        if leases_dir == runtime_state.lease_dirs(gen1)[0]:
            lease_in_lock.set()
            assert gc_tried.wait(15)
        return real_prune(leases_dir)

    monkeypatch.setattr(runtime_state, "_prune_unlocked_leases", gated_prune)

    def take_lease():
        releases.append(runtime_state.lease_directory(gen1))

    t1 = threading.Thread(target=take_lease, daemon=True)
    t1.start()
    try:
        assert lease_in_lock.wait(15)
        assert gc.collect_idle_install_states(installs, retention_days=7) == []
        gc_tried.set()
        t1.join(15)
        # Lease is now held on disk: GC still skips.
        assert gc.collect_idle_install_states(installs, retention_days=7) == []
        assert state1.is_dir()
    finally:
        gc_tried.set()
        t1.join(15)
        for rel in releases:
            rel()

    # Order 2: GC holds exclusive lifetime lock first; lease_directory waits until GC finishes
    # and then sees .lease-managed gone without recreating gen/.leases.
    monkeypatch.setattr(runtime_state, "_prune_unlocked_leases", real_prune)
    wt2 = tmp_path / "code" / "wt_gc_first"
    wt2.mkdir(parents=True)
    state2 = _state(installs, "gc1st001", wt2)
    gen2 = (
        state2 / "environments" / "gen"
        if target_kind == "environments"
        else state2 / "pm-runtime" / "generations" / "gen"
    )
    gen2.mkdir(parents=True, exist_ok=True)
    (gen2 / ".lease-managed").touch()
    _age(state2, 10)

    gc_holding = threading.Event()
    lease_waiting = threading.Event()
    lease_done = threading.Event()
    lease_errors: list[BaseException] = []
    real_lock_path = pm.filesystem.lock_path
    target_lock = pm.filesystem.install_state_lock_path(state2)

    def observed_lock_path(path, *args, **kwargs):
        if path == target_lock and kwargs.get("shared") is True:
            lease_waiting.set()
        return real_lock_path(path, *args, **kwargs)

    def wait_lease():
        try:
            assert gc_holding.wait(15)
            rel = runtime_state.lease_directory(gen2)
            rel()
        except BaseException as exc:
            lease_errors.append(exc)
        finally:
            lease_done.set()

    t2 = threading.Thread(target=wait_lease, daemon=True)
    t2.start()

    real_leased = gc._leased

    def gc_barrier(s):
        if s == state2:
            gc_holding.set()
            assert lease_waiting.wait(15)
        return real_leased(s)

    monkeypatch.setattr(pm.filesystem, "lock_path", observed_lock_path)
    monkeypatch.setattr(gc, "_leased", gc_barrier)
    try:
        removed = gc.collect_idle_install_states(installs, retention_days=7)
        assert lease_done.wait(15)
    finally:
        gc_holding.set()
        t2.join(15)

    assert not lease_errors
    assert removed == [state2]
    assert not state2.exists()


def test_boolean_retention_values_are_rejected(tmp_path):
    """YAML booleans (true/false) must never be coerced to 1-day retention."""
    from pm.install_states import (
        collect_idle_install_states,
        collect_orphan_install_states,
        idle_install_states,
    )

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "worktrees:\n  idle_install_retention_days: true\n  install_state_retention_days: true\n",
        encoding="utf-8",
    )
    installs = home / "installs"
    wt = tmp_path / "code" / "wt_bool"
    wt.mkdir(parents=True)
    idle = _state(installs, "boolidle", wt)
    unprovable_orphan = _state(installs, "boolorph", tmp_path / "unmounted" / "gone")
    _age(idle, 30)
    _age(unprovable_orphan, 30)

    assert idle_install_states(installs) == []
    assert idle_install_states(installs, retention_days=True) == []
    assert collect_idle_install_states(installs) == []
    assert collect_idle_install_states(installs, retention_days=True) == []
    assert collect_orphan_install_states(installs) == []
    assert idle.is_dir() and unprovable_orphan.is_dir()


def test_idle_gc_conservatively_excludes_unsupported_direct_launchers(tmp_path):
    """Developer checkouts with a local .hermes/bin/hermes launcher and updateMechanism != 'self'
    are conservatively excluded from idle GC, while self-managed and launcher-less checkouts are eligible."""
    from pm.install_states import collect_idle_install_states

    installs = tmp_path / "home" / "installs"

    # 1. Launcher-less developer worktree (recreated by scripts/run-in-hermes-env / setup-hermes.sh).
    wt_plain = tmp_path / "code" / "wt_plain"
    wt_plain.mkdir(parents=True)
    (wt_plain / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    state_plain = _state(installs, "plain001", wt_plain)

    # 2. Developer checkout with local launcher and no self-update stamp -> conservatively excluded.
    wt_dev_launcher = tmp_path / "code" / "wt_dev_launcher"
    (wt_dev_launcher / ".hermes" / "bin").mkdir(parents=True)
    launcher_name = "hermes.exe" if os.name == "nt" else "hermes"
    (wt_dev_launcher / ".hermes" / "bin" / launcher_name).write_text("#!/bin/sh\n", encoding="utf-8")
    state_dev_launcher = _state(installs, "devlnch1", wt_dev_launcher)

    # 3. Self-managed checkout with local launcher + updateMechanism == 'self' -> eligible.
    wt_self = tmp_path / "code" / "wt_self"
    (wt_self / ".hermes" / "bin").mkdir(parents=True)
    (wt_self / ".hermes" / "bin" / launcher_name).write_text("#!/bin/sh\n", encoding="utf-8")
    (wt_self / "install-stamp.json").write_text('{"updateMechanism": "self"}', encoding="utf-8")
    state_self = _state(installs, "selflnch", wt_self)

    for s in (state_plain, state_dev_launcher, state_self):
        _age(s, 10)

    removed = collect_idle_install_states(installs, retention_days=7)
    assert removed == [state_plain, state_self]
    assert not state_plain.exists() and not state_self.exists()
    assert state_dev_launcher.is_dir()
