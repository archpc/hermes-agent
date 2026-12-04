"""Reclaim per-checkout dependency state whose checkout is gone or idle.

Dependency state lives under ``<home>/installs/<install_key>`` where the key hashes the
checkout path (:func:`pm.environments.install_key`). Every ``hermes -w`` worktree, review tree
or scratch clone that boots the agent therefore commits a full environment (venv, test venv,
PM runtime, ~200 MB each), and nothing removed it when the tree was deleted: one developer
host carried 402 such orphans (80 GB) after a fortnight of worktree campaigns.

The state dir records the checkout it belongs to in ``inputs/.project-root`` (written by
:func:`pm.environments.record_activation_inputs`). A missing path alone does not prove the
checkout is gone: a data root shared with a container (``-v ~/.hermes:/opt/data``) or an
unmounted volume records paths this process cannot see. So a dir is an orphan only when its
checkout sat where this process can see that it was deleted -- under the data root that owns
``installs/`` (scratch clones, the runtime checkout) or directly in a ``.worktrees/`` dir that
still exists. Removal still fails closed on anything a live process could hold: the shared
external lifetime lock (``installs/.locks/<key>.install.lock``), any inner install/prepare
lock (both ``locks/`` and legacy in-tree paths), or a dependency / PM runtime generation lease.

A checkout elsewhere (``~/.cache/review-1/head``, a scratch clone outside the data root) can never
be proved deleted, so its missing checkout alone would keep the state forever. It is reclaimed
once the state has also gone unused for ``worktrees.install_state_retention_days``: every sync
recreates ``inputs/`` and every launch takes a generation lease (moving its
dir under ``leases/``), so a checkout that still exists behind a mount boundary and is used at all
keeps its state. One unused for longer is rebuilt by ``hermes pm repair`` / the next activation.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import time
from collections.abc import Callable, Collection
from pathlib import Path

from pm.filesystem import long_root

logger = logging.getLogger(__name__)


def _positive_retention_seconds(days: object) -> float | None:
    """Convert positive numeric retention *days* to seconds; reject booleans and <=0."""
    if isinstance(days, bool) or not isinstance(days, (int, float)) or days <= 0:
        return None
    return days * 86400


def _provably_deleted(root: Path, *data_roots: Path) -> bool:
    if root.exists():
        return False
    if any(root.is_relative_to(data_root) for data_root in data_roots):
        return True
    return root.parent.name == ".worktrees" and root.parent.is_dir()


def _activity_paths(state: Path) -> list[Path]:
    """Paths whose mtime advances on sync, testenv build, or generation lease."""
    paths = [state / "inputs", state / "facts.json", state / "test-environment" / "active.json",
             *state.glob("leases/*/*")]
    for generations in (state / "environments", state / "pm-runtime" / "generations"):
        if generations.is_dir():
            paths += [generation / ".leases" for generation in generations.iterdir()]
    return paths


def _last_used(state: Path) -> float:
    """Newest mtime among what a sync (``inputs/`` is recreated, ``facts.json`` rewritten),
    a testenv build (``test-environment/active.json``), or a launch (a generation's lease dir,
    under ``leases/`` or an earlier release's ``.leases``) moves. Not the state dir itself: a
    part-way removal moves it, and that must not restart the clock for the retry."""
    mtimes = [0.0]
    for path in _activity_paths(state):
        with contextlib.suppress(OSError):
            mtimes.append(path.lstat().st_mtime)
    return max(mtimes)


def _last_used_ns(state: Path) -> int:
    """Nanosecond counterpart to :func:`_last_used` for comparing against reclaim tombstones."""
    mtimes = [0]
    for path in _activity_paths(state):
        with contextlib.suppress(OSError):
            mtimes.append(path.lstat().st_mtime_ns)
    return max(mtimes)


def _reclaiming_marker(state: Path) -> Path:
    """External tombstone recording an in-progress collection of *state*."""
    return state.parent / ".locks" / f"{state.name}.reclaiming"


def _mark_reclaiming(state: Path) -> None:
    marker = _reclaiming_marker(state)
    with contextlib.suppress(OSError):
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        stamp_ns = max(time.time_ns(), _last_used_ns(state))
        os.utime(marker, ns=(stamp_ns, stamp_ns))


def _clear_reclaiming(state: Path) -> None:
    with contextlib.suppress(OSError):
        _reclaiming_marker(state).unlink()


def _is_reclaiming(state: Path) -> bool:
    """True when *state* has an interrupted collection tombstone with no newer user activity."""
    marker = _reclaiming_marker(state)
    try:
        marker_ns = marker.lstat().st_mtime_ns
    except OSError:
        return False
    if _last_used_ns(state) > marker_ns:
        _clear_reclaiming(state)
        return False
    return True


def _retention_seconds(data_root: Path) -> float | None:
    """The store-wide retention, from the config of the data root that owns ``installs/``.
    Every profile of that root shares the store, so the active profile's config must not decide
    for the others: a named profile without the key would apply the default to a state the root
    opted out of reclaiming."""
    from hermes_cli.config import cfg_get, load_config_readonly
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(data_root)
    try:
        days = cfg_get(load_config_readonly(), "worktrees", "install_state_retention_days", default=14)
    finally:
        reset_hermes_home_override(token)
    return _positive_retention_seconds(days)


def _orphan_data_roots(installs: Path) -> tuple[Path, ...]:
    logical = installs.parent
    resolved = installs.resolve().parent
    roots = [resolved]
    with contextlib.suppress(OSError):
        logical_resolved = logical.resolve()
        if logical_resolved not in roots:
            roots.append(logical_resolved)
    if logical not in roots:
        roots.append(logical)
    return tuple(roots)


def _is_orphan(state: Path, data_roots: tuple[Path, ...], retention: float | None) -> bool:
    if not state.is_dir() or state.is_symlink() or state.name.startswith("."):
        return False
    record = state / "inputs" / ".project-root"
    if not record.is_file():
        return _is_reclaiming(state) and not any(state.iterdir())
    try:
        root = record.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return False
    if not root or Path(root).exists():
        return False
    if _is_reclaiming(state):
        return True
    return _provably_deleted(Path(root), *data_roots) or (
        retention is not None and time.time() - _last_used(state) > retention)


def orphan_install_states(installs: Path) -> list[Path]:
    """State dirs whose recorded checkout is provably deleted, or missing and unused past the
    retention period. Dirs without a record, and dirs whose checkout exists, are left alone."""
    if not installs.is_dir():
        return []
    data_roots = _orphan_data_roots(installs)
    retention = _retention_seconds(installs.parent)
    return [state for state in sorted(installs.iterdir()) if _is_orphan(state, data_roots, retention)]


@contextlib.contextmanager
def _install_lock(state: Path):
    """Hold the external per-state lifetime lock exclusively without waiting.

    Lives outside *state* (``installs/.locks/<key>.install.lock``) so it survives removal of
    *state*, never modifies ``state.lstat().st_mtime``, and remains held through ``state.rmdir()``.
    """
    from pm.filesystem import install_state_lock

    with install_state_lock(state, timeout=0, exclusive=True) as locked:
        yield locked


_INNER_LOCK_PATHS = (
    ("locks", "install.lock"),
    (".install.lock",),
    ("locks", "prepare.lock"),
    ("pm-runtime", ".prepare.lock"),
    ("test-environment", ".install.lock"),
)


@contextlib.contextmanager
def _hold_existing_inner_locks(state: Path):
    """Non-blocking probe of any existing inner lock files inside *state* (never creates files).

    Protects against external or pre-upgrade processes that hold an inner lock directly without
    holding the external lifetime lock, without touching ``state.lstat().st_mtime``.
    """
    from pm.filesystem import lock_fd

    fds: list[int] = []
    ok = True
    try:
        for parts in _INNER_LOCK_PATHS:
            lock_file = state.joinpath(*parts)
            try:
                fd = os.open(lock_file, os.O_RDWR)
            except FileNotFoundError:
                continue
            except OSError:
                ok = False
                break
            fds.append(fd)
            try:
                if not lock_fd(fd, wait=False):
                    ok = False
                    break
            except OSError:
                ok = False
                break
        yield ok
    finally:
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)


def _leased(state: Path) -> bool:
    """True while a generation lease (dependency env or PM runtime) is held."""
    from hermes_cli.runtime_state import leases_held

    for generations in (state / "environments", state / "pm-runtime" / "generations"):
        if generations.is_dir():
            for generation in generations.iterdir():
                if generation.is_dir() and leases_held(generation):
                    return True
    return False


_KEPT_UNTIL_LAST = frozenset({"inputs", ".install.lock", "locks"})


def _unlink_locks(state: Path) -> None:
    for lock in (state / ".install.lock", *(state / "locks").glob("*")):
        with contextlib.suppress(OSError):
            lock.unlink()
    with contextlib.suppress(OSError):
        (state / "locks").rmdir()


def _remove_contents(state: Path) -> bool:
    """Remove everything but the record and the held lock; True when nothing else is left.
    The record goes last, and only once everything else is gone: the startup prune runs on a
    daemon thread and a removal can fail part-way (an open file on Windows, a read-only dir), and
    a dir that lost its record first would never be recognised again."""
    for child in state.iterdir():
        if child.name in _KEPT_UNTIL_LAST:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(long_root(child), ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                child.unlink()
    return not any(child.name not in _KEPT_UNTIL_LAST for child in state.iterdir())


def _remove_inputs(state: Path) -> bool:
    """Remove ``state/inputs`` keeping ``.project-root`` until every sibling inside ``inputs`` is gone."""
    inputs = state / "inputs"
    if not inputs.exists() and not inputs.is_symlink():
        return True
    if inputs.is_symlink() or not inputs.is_dir():
        with contextlib.suppress(OSError):
            inputs.unlink()
        return not inputs.exists() and not inputs.is_symlink()
    for child in inputs.iterdir():
        if child.name == ".project-root":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(long_root(child), ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                child.unlink()
    remaining = [child.name for child in inputs.iterdir()]
    if any(name != ".project-root" for name in remaining):
        return False
    with contextlib.suppress(OSError):
        (inputs / ".project-root").unlink()
    with contextlib.suppress(OSError):
        inputs.rmdir()
    return not inputs.exists()


def _reclaim_state(state: Path, eligible: Callable[[], bool], label: str) -> bool:
    """Atomically verify eligibility, remove contents + inputs + state dir under the external lock."""
    with _install_lock(state) as locked:
        if not locked:
            logger.debug("%s install state %s is held; skipped", label, state.name)
            return False
        with _hold_existing_inner_locks(state) as inner_ok:
            if not inner_ok or not eligible() or _leased(state):
                logger.debug("%s install state %s is held, leased, or back in use; skipped", label, state.name)
                return False
            _mark_reclaiming(state)
            emptied = _remove_contents(state)
            inputs_gone = emptied and _remove_inputs(state)
            if inputs_gone and os.name != "nt":
                _unlink_locks(state)
        if not inputs_gone:
            _mark_reclaiming(state)
            logger.debug("%s install state %s only partly removed; retried next pass", label, state.name)
            return False
        # Still under the external lifetime lock: no peer collector or launcher can race rmdir().
        with contextlib.suppress(OSError):
            if os.name == "nt":
                _unlink_locks(state)
            state.rmdir()
        if not state.exists():
            _clear_reclaiming(state)
            return True
        _mark_reclaiming(state)
        return False


def collect_orphan_install_states(installs: Path) -> list[Path]:
    """Remove every unheld orphan state dir under *installs*; returns what was removed.

    Each candidate is re-checked under its external lifetime lock right before removal: removing
    a large orphan takes long enough for another state to be synced or launched (lease taken and
    released) since the candidates were listed, and that use must keep it.
    """
    if not installs.is_dir():
        return []
    data_roots = _orphan_data_roots(installs)
    retention = _retention_seconds(installs.parent)
    removed: list[Path] = []
    for state in [s for s in sorted(installs.iterdir()) if _is_orphan(s, data_roots, retention)]:
        if _reclaim_state(state, lambda s=state: _is_orphan(s, data_roots, retention), "orphan"):
            removed.append(state)
    return removed


def _idle_retention_seconds(data_root: Path) -> float | None:
    """Idle-environment retention (days) from the logical data root's config; default 7, <=0 disables."""
    from hermes_cli.config import cfg_get, load_config_readonly
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(data_root)
    try:
        days = cfg_get(load_config_readonly(), "worktrees", "idle_install_retention_days", default=7)
    finally:
        reset_hermes_home_override(token)
    return _positive_retention_seconds(days)


def _protected_install_keys(logical_root: Path, extra: Collection[str] = ()) -> set[str]:
    """Keys that idle GC must never remove: the executing checkout and the primary home checkout."""
    from pm.environments import install_key
    from pm.paths import install_root, repo_root

    protected = set(extra)
    for candidate in (repo_root(), install_root(), logical_root / "hermes-agent"):
        with contextlib.suppress(OSError):
            if candidate.exists():
                protected.add(install_key(candidate))
    return protected


def _is_primary_checkout(state: Path, logical_root: Path) -> bool:
    """True when *state*'s recorded project root resolves to the primary or executing checkout."""
    from pm.paths import install_root, repo_root

    record = state / "inputs" / ".project-root"
    if not record.is_file():
        return False
    try:
        raw = record.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return True  # fail closed on unreadable record
    if not raw:
        return False
    try:
        recorded = Path(raw).resolve()
    except OSError:
        return True
    for candidate in (repo_root(), install_root(), logical_root / "hermes-agent"):
        with contextlib.suppress(OSError):
            if candidate.exists() and recorded == candidate.resolve():
                return True
    return False


def _has_unsupported_direct_launcher(state: Path) -> bool:
    """True when *state*'s existing checkout has a checkout-local ``hermes`` launcher that
    does not auto-sync on boot (``updateMechanism != "self"``).

    Developer checkouts activated via ``scripts/run-in-hermes-env`` / ``source activate``
    recreate removed state automatically, and ``self``-managed checkouts auto-sync in
    ``prepare_launch``. A non-``self`` checkout with ``.hermes/bin/hermes`` would instead
    fail direct launch with ``NoCommittedEnvironment`` until manual ``hermes pm repair``,
    so idle GC conservatively leaves it alone.
    """
    record = state / "inputs" / ".project-root"
    if not record.is_file():
        return False
    try:
        raw = record.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return True  # fail closed on unreadable record
    if not raw:
        return False
    root = Path(raw)
    if not root.is_dir():
        return False
    launcher_dir = root / ".hermes" / "bin"
    names = ("hermes.exe", "hermes.cmd") if os.name == "nt" else ("hermes",)
    if not any((launcher_dir / name).is_file() for name in names):
        return False
    stamp_path = root / "install-stamp.json"
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return True
    return not (isinstance(stamp, dict) and stamp.get("updateMechanism") == "self")


def _state_last_used(state: Path) -> float:
    """Newest activity timestamp for *state*, falling back to *state*'s own mtime if no markers exist."""
    used = _last_used(state)
    if used > 0.0:
        return used
    with contextlib.suppress(OSError):
        return state.lstat().st_mtime
    return 0.0


def _is_idle(state: Path, logical_root: Path, retention: float | None, protected: set[str]) -> bool:
    if retention is None or not state.is_dir() or state.is_symlink() or state.name.startswith("."):
        return False
    if state.name in protected or _is_primary_checkout(state, logical_root):
        return False
    if _has_unsupported_direct_launcher(state):
        return False
    if _is_reclaiming(state):
        return True
    last = _state_last_used(state)
    return last > 0.0 and (time.time() - last) > retention


def _resolve_idle_retention(logical_root: Path, retention_days: float | None) -> float | None:
    if retention_days is not None:
        return _positive_retention_seconds(retention_days)
    return _idle_retention_seconds(logical_root)


def idle_install_states(
    installs: Path,
    *,
    retention_days: float | None = None,
    protected_keys: Collection[str] = (),
) -> list[Path]:
    """Non-primary install state dirs under *installs* unused past *retention_days* (default 7)."""
    if not installs.is_dir():
        return []
    logical_root = installs.parent
    retention = _resolve_idle_retention(logical_root, retention_days)
    if retention is None:
        return []
    protected = _protected_install_keys(logical_root, protected_keys)
    return [state for state in sorted(installs.iterdir()) if _is_idle(state, logical_root, retention, protected)]


def collect_idle_install_states(
    installs: Path,
    *,
    retention_days: float | None = None,
    protected_keys: Collection[str] = (),
) -> list[Path]:
    """Conservatively remove unheld, unleased, non-primary install state dirs unused past retention.

    Re-checks idleness and leases under each state's external lifetime lock right before removal.
    Leaves source checkouts, worktrees, and lockfiles untouched so ``pm`` recreates on demand.
    """
    if not installs.is_dir():
        return []
    logical_root = installs.parent
    retention = _resolve_idle_retention(logical_root, retention_days)
    if retention is None:
        return []
    protected = _protected_install_keys(logical_root, protected_keys)
    removed: list[Path] = []
    for state in [s for s in sorted(installs.iterdir()) if _is_idle(s, logical_root, retention, protected)]:
        if _reclaim_state(state, lambda s=state: _is_idle(s, logical_root, retention, protected), "idle"):
            removed.append(state)
    return removed


def run_install_state_gc(installs: Path, *, min_interval_hours: int = 24) -> dict[str, int | bool]:
    """Throttled periodic sweep for gateway housekeeping (never raises)."""
    result: dict[str, int | bool] = {"skipped": False, "orphans": 0, "idle": 0}
    if not installs.is_dir():
        result["skipped"] = True
        return result
    marker = installs / ".last_install_gc"
    now = time.time()
    with contextlib.suppress(OSError):
        if not marker.is_symlink() and marker.is_file() and (now - marker.lstat().st_mtime) < min_interval_hours * 3600:
            result["skipped"] = True
            return result
    try:
        orphans = collect_orphan_install_states(installs)
        idle = collect_idle_install_states(installs)
        result["orphans"] = len(orphans)
        result["idle"] = len(idle)
        with contextlib.suppress(OSError):
            if not marker.is_symlink():
                marker.write_text(f"{now}\n", encoding="utf-8")
        if orphans or idle:
            logger.info("pm install_states gc: removed %d orphan and %d idle install state(s)",
                        len(orphans), len(idle))
    except Exception as exc:  # pragma: no cover - defensive housekeeping guard
        logger.warning("pm install_states gc failed: %s", exc)
    return result
