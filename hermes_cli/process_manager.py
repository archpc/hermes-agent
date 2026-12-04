"""Unified Hermes-owned process inventory, inspection, lifecycle control, and reaping.

Aggregates Hermes-owned processes across:
1. ``spawn-ledger.json`` (gateway, serve/dashboard, mcp-helper, cli, etc.)
2. ``gateway_state.json`` (gateway daemon runtime state)
3. ``processes.json`` (:class:`tools.process_registry.ProcessRegistry` background jobs)
4. ``coordination.db`` / ``state.db`` (``async_delegations`` table)
5. ``cache/hermes-tmux/sessions/*/watch.pid`` (verified by birth/argv)

All live-process checks verify birth identity (``create_time`` / ``boot_start`` /
``host_start_time``) before attributing ownership or sending any signal, so PID
reuse never targets an unrelated process.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import sqlite3
import subprocess
import time
from contextlib import ExitStack, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Optional

from hermes_cli import process_identity as _pi
from utils import atomic_json_write

logger = logging.getLogger(__name__)

_SUBSYSTEM_BY_PURPOSE = {
    "gateway": "gateway",
    "serve": "dashboard",
    "dashboard": "dashboard",
    "mcp-helper": "mcp",
    "cli": "cli",
    "rea": "rea",
    "testbench": "testbench",
}

_LIVE_DELEGATION_STATES = frozenset({"running", "pending", "queued", "dispatched", "in_progress", "started"})
_UNHEALTHY_STATES = frozenset({"degraded", "unhealthy", "failed_init", "circuit_open", "orphaned"})
_DEFAULT_RESTART_WAIT_TIMEOUT = 15.0


def _resolve_hermes_home(hermes_home: Optional[Path | str] = None) -> Path:
    if hermes_home is not None:
        return Path(hermes_home)
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home())


def _resolve_installed_release(installed_release: Optional[str] = None) -> str:
    if installed_release:
        try:
            return os.path.realpath(str(installed_release))
        except OSError:
            return str(installed_release)
    try:
        from hermes_cli._startup_fast import project_root_str
        return os.path.realpath(project_root_str())
    except Exception:
        return os.path.realpath(str(Path(__file__).resolve().parents[1]))


def _is_same_or_subpath(candidate: str, root: str) -> bool:
    if not candidate or not root:
        return False
    try:
        cand_real = os.path.realpath(candidate)
        root_real = os.path.realpath(root)
        return cand_real == root_real or cand_real.startswith(root_real + os.sep)
    except OSError:
        return candidate == root


def _infer_tool_installed_release(
    home: Path,
    command: str,
    resolved_release: str,
    subsystem: str,
    default_installed_release: str,
) -> str:
    """Resolve the installed release target for *subsystem*/*command* rather than conflating tool
    releases (e.g. ~/.hermes/tools/rea -> rea-releases/<sha>) with hermes-agent's own root."""
    tools_dir = home / "tools"
    tools_prefix = str(tools_dir) + os.sep
    symlink_target = ""
    fallback_target = ""
    for tok in (command or "").split():
        if tools_prefix in tok:
            idx = tok.find(tools_prefix)
            rest = tok[idx + len(tools_prefix):]
            tool_name = rest.split(os.sep, 1)[0]
            if tool_name:
                cand = tools_dir / tool_name
                if cand.is_symlink():
                    try:
                        symlink_target = os.path.realpath(str(cand))
                        break
                    except OSError:
                        symlink_target = str(cand)
                elif cand.exists() and not fallback_target:
                    try:
                        fallback_target = os.path.realpath(str(cand))
                    except OSError:
                        fallback_target = str(cand)
    if symlink_target:
        return symlink_target
    if fallback_target:
        return fallback_target
    if resolved_release:
        rel_marker = "-releases" + os.sep
        if tools_prefix in resolved_release and rel_marker in resolved_release:
            rest = resolved_release.split(tools_prefix, 1)[1]
            prefix_part = rest.split(rel_marker, 1)[0]
            cand = tools_dir / prefix_part
            if cand.is_symlink() or cand.exists():
                try:
                    return os.path.realpath(str(cand))
                except OSError:
                    return str(cand)
    if subsystem in ("gateway", "dashboard"):
        return default_installed_release
    if resolved_release:
        return default_installed_release
    return ""


def _compute_release_drift(resolved_release: str, installed_release: str, subsystem: str) -> bool:
    if not resolved_release or not installed_release:
        return False
    if _is_same_or_subpath(resolved_release, installed_release):
        return False
    if subsystem == "mcp":
        # External system runtimes (e.g. /usr/bin/npx, /opt/homebrew/bin/node) are not Hermes
        # releases unless their path no longer exists on disk or points inside a Hermes tree.
        if not os.path.exists(resolved_release):
            return True
        lowered = resolved_release.lower()
        if "hermes" not in lowered and ".hermes" not in lowered:
            return False
    return True


def _parse_etime_seconds(etime: str) -> Optional[float]:
    """Parse ``ps`` ``etime`` (``[[dd-]hh:]mm:ss``) into seconds."""
    raw = (etime or "").strip()
    if not raw:
        return None
    try:
        days = 0
        if "-" in raw:
            d_part, raw = raw.split("-", 1)
            days = int(d_part)
        parts = [int(p) for p in raw.split(":")]
        if len(parts) == 2:
            hours, mins, secs = 0, parts[0], parts[1]
        elif len(parts) == 3:
            hours, mins, secs = parts
        else:
            return None
        return float(days * 86400 + hours * 3600 + mins * 60 + secs)
    except (ValueError, TypeError):
        return None


def _probe_via_ps(pid: int) -> Optional[dict[str, Any]]:
    """Cross-platform ``ps`` fallback (macOS, FreeBSD, Linux) when psutil is unavailable."""
    if os.name == "nt":
        return None
    try:
        res = subprocess.run(
            [
                "ps", "-ww", "-p", str(int(pid)),
                "-o", "ppid=", "-o", "pgid=", "-o", "stat=",
                "-o", "rss=", "-o", "%cpu=", "-o", "etime=", "-o", "args=",
            ],
            capture_output=True, text=True, timeout=2.0, check=False,
        )
    except Exception:
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None
    line = res.stdout.strip().splitlines()[0].strip()
    parts = line.split(None, 6)
    if len(parts) < 6:
        return None
    try:
        ppid = int(parts[0])
        pgid = int(parts[1])
        stat = parts[2].upper()
        if stat.startswith("Z"):
            return None
        rss_kb = int(parts[3])
        cpu_pct = float(parts[4])
        uptime_s = _parse_etime_seconds(parts[5])
        cmd = parts[6] if len(parts) > 6 else ""
        now = time.time()
        return {
            "pid": int(pid),
            "ppid": ppid,
            "pgid": pgid,
            "create_time": (now - uptime_s) if uptime_s is not None else None,
            "boot_start": None,
            "cpu_percent": cpu_pct,
            "rss_bytes": rss_kb * 1024,
            "uptime_s": uptime_s,
            "command": cmd,
            "is_zombie": False,
        }
    except (ValueError, TypeError):
        return None


def _probe_live_process(pid: Optional[int]) -> Optional[dict[str, Any]]:
    """Inspect a live process via ``psutil`` with ``ps`` fallback. Returns None if dead."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        import psutil
        proc = psutil.Process(pid)
        if not proc.is_running():
            return None
        status = None
        is_zombie = False
        if os.name != "nt":
            with suppress(psutil.Error):
                status = proc.status()
                is_zombie = status == getattr(psutil, "STATUS_ZOMBIE", "zombie")
        if is_zombie:
            return None
        create_time = _pi.process_birth(proc)
        b_start = _pi.boot_start(proc)
        ppid = None
        with suppress(psutil.Error):
            ppid = proc.ppid()
        pgid = None
        if os.name == "posix":
            with suppress(OSError):
                pgid = os.getpgid(pid)
        cpu_pct = None
        with suppress(psutil.Error):
            cpu_pct = float(proc.cpu_percent(interval=None))
        rss_bytes = None
        with suppress(psutil.Error):
            rss_bytes = int(proc.memory_info().rss)
        cmd = ""
        with suppress(psutil.Error):
            cmdline = proc.cmdline()
            cmd = " ".join(cmdline[:20]) if cmdline else proc.name()
        return {
            "pid": pid,
            "ppid": ppid,
            "pgid": pgid,
            "create_time": create_time,
            "boot_start": b_start,
            "cpu_percent": cpu_pct,
            "rss_bytes": rss_bytes,
            "uptime_s": max(0.0, time.time() - create_time) if create_time else None,
            "command": cmd,
            "is_zombie": False,
        }
    except ImportError:
        return _probe_via_ps(pid)
    except Exception as exc:
        # psutil.NoSuchProcess -> definitely dead; AccessDenied -> try ps fallback
        name = type(exc).__name__
        if name == "NoSuchProcess":
            return None
        return _probe_via_ps(pid)


def _verify_incarnation(
    live: Optional[dict[str, Any]],
    *,
    create_time: Optional[float] = None,
    boot_start_val: Optional[float] = None,
    boot_id: Optional[str] = None,
    host_start_time: Optional[int] = None,
    pid: Optional[int] = None,
) -> tuple[bool, str]:
    """Verify *live* is the recorded process incarnation (anti-PID-reuse)."""
    if live is None:
        return False, "process_dead"
    live_boot = _pi._live_boot_id()
    if isinstance(boot_id, str) and boot_id and live_boot is not None and boot_id != live_boot:
        return False, "earlier_boot"
    if boot_start_val is not None and live.get("boot_start") is not None:
        if float(live["boot_start"]) == float(boot_start_val):
            return True, ""
        return False, "pid_reused"
    if create_time is not None and live.get("create_time") is not None:
        if abs(float(live["create_time"]) - float(create_time)) < 2.0:
            return True, ""
        return False, "pid_reused"
    if host_start_time is not None and isinstance(pid, int) and pid > 0:
        try:
            from gateway.status import get_process_start_time
            current_start = get_process_start_time(pid)
            if current_start is not None:
                if abs(int(current_start) - int(host_start_time)) <= 2:
                    return True, ""
                return False, "pid_reused"
        except Exception:
            pass
    return False, "unverified_identity"


_TREE_SNAPSHOT: ContextVar[Optional[tuple[dict[int, list[tuple[int, list[str]]]], dict[int, list[tuple[int, list[str]]]]]]] = ContextVar(
    "_TREE_SNAPSHOT", default=None
)


def _build_tree_snapshot() -> Optional[tuple[dict[int, list[tuple[int, list[str]]]], dict[int, list[tuple[int, list[str]]]]]]:
    """Single-pass process table snapshot: (by_ppid, by_pgid) for fast descendant lookup."""
    try:
        import psutil
    except ImportError:
        return None
    by_ppid: dict[int, list[tuple[int, list[str]]]] = {}
    by_pgid: dict[int, list[tuple[int, list[str]]]] = {}
    with suppress(Exception):
        for p in psutil.process_iter(["pid", "ppid", "cmdline"]):
            cpid = p.info.get("pid")
            if not isinstance(cpid, int) or cpid <= 0:
                continue
            cmd = p.info.get("cmdline") or []
            cppid = p.info.get("ppid")
            if isinstance(cppid, int):
                by_ppid.setdefault(cppid, []).append((cpid, cmd))
            if os.name == "posix":
                with suppress(OSError):
                    cpgid = os.getpgid(cpid)
                    by_pgid.setdefault(cpgid, []).append((cpid, cmd))
    return by_ppid, by_pgid


def _collect_verified_descendants(
    pid: int,
    pgid: Optional[int],
    pgid_leader_birth: Optional[float],
    live_create_time: Optional[float],
) -> list[int]:
    """Collect verified child/process-group descendant PIDs for a live verified process."""
    found: set[int] = set()
    snap = _TREE_SNAPSHOT.get()
    if snap is not None:
        by_ppid, by_pgid = snap
        stack = [pid]
        seen_parent = {pid}
        while stack:
            cur = stack.pop()
            for cpid, cmd in by_ppid.get(cur, ()):
                if cpid == pid:
                    continue
                if _pi.is_owner_death_supervisor(cmd):
                    continue
                found.add(cpid)
                if cpid not in seen_parent:
                    seen_parent.add(cpid)
                    stack.append(cpid)
        if os.name == "posix" and isinstance(pgid, int) and pgid > 0:
            leader_ok = False
            if pgid == pid and live_create_time is not None:
                leader_ok = True
            elif pgid_leader_birth is not None:
                leader_live = _probe_live_process(pgid)
                if leader_live and leader_live.get("create_time") is not None:
                    leader_ok = abs(float(leader_live["create_time"]) - float(pgid_leader_birth)) < 2.0
            if leader_ok:
                for cpid, cmd in by_pgid.get(pgid, ()):
                    if cpid == pid or cpid in found:
                        continue
                    if not _pi.is_owner_death_supervisor(cmd):
                        found.add(cpid)
        return sorted(found)

    try:
        import psutil
        proc = psutil.Process(pid)
        for child in proc.children(recursive=True):
            if child.pid == pid:
                continue
            with suppress(psutil.Error):
                if _pi.is_owner_death_supervisor(child.cmdline()):
                    continue
            found.add(child.pid)
        # Also include surviving members of an owned process group when the leader birth is verified.
        if os.name == "posix" and isinstance(pgid, int) and pgid > 0:
            leader_ok = False
            if pgid == pid and live_create_time is not None:
                leader_ok = True
            elif pgid_leader_birth is not None:
                leader_live = _probe_live_process(pgid)
                if leader_live and leader_live.get("create_time") is not None:
                    leader_ok = abs(float(leader_live["create_time"]) - float(pgid_leader_birth)) < 2.0
            if leader_ok:
                for p in psutil.process_iter(["pid", "cmdline"]):
                    cpid = p.info["pid"]
                    if not isinstance(cpid, int) or cpid <= 0 or cpid == pid or cpid in found:
                        continue
                    try:
                        if os.getpgid(cpid) == pgid:
                            if not _pi.is_owner_death_supervisor(p.info.get("cmdline") or []):
                                found.add(cpid)
                    except OSError:
                        continue
    except Exception:
        pass
    return sorted(found)


def _make_record(
    *,
    proc_id: str,
    pid: Optional[int],
    ppid: Optional[int] = None,
    pgid: Optional[int] = None,
    create_time: Optional[float] = None,
    boot_start: Optional[float] = None,
    boot_id: Optional[str] = None,
    host: str = "",
    profile: str = "",
    hermes_home: str = "",
    session: str = "",
    worker: str = "",
    subsystem: str = "cli",
    lifecycle_policy: str = "session-scoped",
    ownership_mode: str = "",
    alive: bool = False,
    orphan: bool = False,
    stale: bool = False,
    stale_reason: str = "",
    health: str = "exited",
    failure_reason: str = "",
    cpu_percent: Optional[float] = None,
    rss_bytes: Optional[int] = None,
    uptime_s: Optional[float] = None,
    resolved_release: str = "",
    installed_release: str = "",
    release_drift: bool = False,
    descendants: Optional[list[int]] = None,
    restart_history: Optional[list[dict]] = None,
    circuit_state: str = "closed",
    restart_budget_remaining: Optional[int] = None,
    outcome_uncertain: bool = False,
    objective_status: str = "",
    restart_eligible: bool = False,
    command: str = "",
    source: str = "",
    spawner_pid: Optional[int] = None,
    spawner_create: Optional[float] = None,
    pgid_leader_birth: Optional[float] = None,
    host_start_time: Optional[int] = None,
) -> dict[str, Any]:
    return {
        "id": proc_id,
        "pid": pid,
        "ppid": ppid,
        "pgid": pgid,
        "create_time": create_time,
        "boot_start": boot_start,
        "boot_id": boot_id,
        "host": host or socket.gethostname(),
        "profile": profile,
        "hermes_home": hermes_home,
        "session": session,
        "worker": worker,
        "subsystem": subsystem,
        "lifecycle_policy": lifecycle_policy,
        "ownership_mode": ownership_mode,
        "alive": alive,
        "orphan": orphan,
        "stale": stale,
        "stale_reason": stale_reason,
        "health": health,
        "failure_reason": failure_reason,
        "cpu_percent": cpu_percent,
        "rss_bytes": rss_bytes,
        "uptime_s": uptime_s,
        "resolved_release": resolved_release,
        "installed_release": installed_release,
        "release_drift": release_drift,
        "descendants": descendants if descendants is not None else [],
        "restart_history": restart_history if restart_history is not None else [],
        "circuit_state": circuit_state or "closed",
        "restart_budget_remaining": restart_budget_remaining,
        "outcome_uncertain": bool(outcome_uncertain),
        "objective_status": objective_status,
        "restart_eligible": bool(restart_eligible),
        "command": command,
        "_source": source,
        "_spawner_pid": spawner_pid,
        "_spawner_create": spawner_create,
        "_pgid_leader_birth": pgid_leader_birth,
        "_host_start_time": host_start_time,
    }


def _strip_internal(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def _compute_health(
    *,
    alive: bool,
    stale: bool,
    orphan: bool,
    circuit_state: str,
    recorded_health: str,
) -> str:
    if stale:
        return "stale"
    if not alive:
        return "exited"
    if circuit_state == "open":
        return "circuit_open"
    if recorded_health in ("failed_init", "draining", "degraded", "unhealthy", "circuit_open"):
        return recorded_health
    if orphan:
        return "orphaned"
    return "healthy"


def _compute_restart_eligible(
    *,
    subsystem: str,
    lifecycle_policy: str,
    circuit_state: str,
    restart_budget_remaining: Optional[int],
    outcome_uncertain: bool,
    command: str,
) -> bool:
    if outcome_uncertain or circuit_state == "open":
        return False
    if restart_budget_remaining is not None and restart_budget_remaining <= 0:
        return False
    if subsystem in ("gateway", "mcp", "dashboard", "rea"):
        return bool(command) or subsystem in ("gateway", "mcp")
    if lifecycle_policy in ("persistent", "shared", "gateway-scoped") and command:
        return True
    return False


def _read_json_safe(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8-sig")
        if not text.strip():
            return None
        return json.loads(text)
    except (OSError, ValueError, TypeError):
        return None


def _collect_ledger(home: Path, installed_release: str) -> list[dict[str, Any]]:
    ledger_path = home / _pi.LEDGER_FILENAME
    entries = _pi._read_ledger(ledger_path)
    if not entries:
        return []
    records: list[dict[str, Any]] = []
    for e in entries:
        pid = e.get("pid")
        if not isinstance(pid, int) or pid <= 0:
            continue
        purpose = str(e.get("purpose") or "")
        subsystem = str(e.get("subsystem") or _SUBSYSTEM_BY_PURPOSE.get(purpose, "cli"))
        worker = str(e.get("worker_id") or "")
        if purpose == "gateway" or subsystem == "gateway":
            proc_id = f"gw:{pid}"
        elif purpose == "mcp-helper" or subsystem == "mcp":
            proc_id = f"mcp:{worker}:{pid}" if worker else f"mcp:{pid}"
        else:
            proc_id = f"ledger:{pid}"
        create_time = e.get("create_time")
        b_start = _pi._entry_boot(e, "boot_start")
        live = _probe_live_process(pid)
        alive, stale_reason = _verify_incarnation(
            live,
            create_time=create_time,
            boot_start_val=b_start if b_start != _pi._EARLIER_BOOT else None,
            boot_id=e.get("boot_id"),
            pid=pid,
        )
        if b_start == _pi._EARLIER_BOOT:
            alive = False
            stale_reason = "earlier_boot"
        stale = not alive
        spawner_dead = _pi.spawner_is_dead(e)
        lifecycle_policy = str(e.get("lifecycle_policy") or (
            "persistent" if subsystem in ("gateway", "dashboard") else "session-scoped"
        ))
        orphan = bool(alive and spawner_dead is True)
        circuit_state = str(e.get("circuit_state") or "closed")
        recorded_health = str(e.get("health") or "")
        health = _compute_health(
            alive=alive, stale=stale, orphan=orphan,
            circuit_state=circuit_state, recorded_health=recorded_health,
        )
        pgid = e.get("pgid") if e.get("pgid") is not None else (live.get("pgid") if live and alive else None)
        pgid_leader_birth = e.get("pgid_leader_birth")
        descendants = (
            _collect_verified_descendants(pid, pgid, pgid_leader_birth, live.get("create_time") if live else None)
            if alive else []
        )
        resolved_release = str(e.get("resolved_release") or "")
        if resolved_release and os.path.exists(resolved_release):
            with suppress(OSError):
                resolved_release = os.path.realpath(resolved_release)
        cmd = (live.get("command") if live and alive else "") or str(e.get("argv") or "")
        proc_installed_release = _infer_tool_installed_release(
            home, cmd, resolved_release, subsystem, installed_release
        )
        drift = _compute_release_drift(resolved_release, proc_installed_release, subsystem)
        outcome_uncertain = bool(e.get("outcome_uncertain", False))
        budget = e.get("restart_budget_remaining")
        records.append(_make_record(
            proc_id=proc_id,
            pid=pid,
            ppid=live.get("ppid") if live and alive else None,
            pgid=pgid,
            create_time=create_time,
            boot_start=e.get("boot_start"),
            boot_id=e.get("boot_id"),
            host=str(e.get("host") or ""),
            profile=str(e.get("profile") or ""),
            hermes_home=str(e.get("hermes_home") or str(home)),
            session=str(e.get("session_id") or ""),
            worker=worker,
            subsystem=subsystem,
            lifecycle_policy=lifecycle_policy,
            ownership_mode=str(e.get("ownership_mode") or ""),
            alive=alive,
            orphan=orphan,
            stale=stale,
            stale_reason=stale_reason,
            health=health,
            failure_reason=str(e.get("failure_reason") or ""),
            cpu_percent=live.get("cpu_percent") if live and alive else None,
            rss_bytes=live.get("rss_bytes") if live and alive else None,
            uptime_s=live.get("uptime_s") if live and alive else None,
            resolved_release=resolved_release,
            installed_release=proc_installed_release,
            release_drift=drift,
            descendants=descendants,
            restart_history=list(e.get("restart_history") or []),
            circuit_state=circuit_state,
            restart_budget_remaining=budget,
            outcome_uncertain=outcome_uncertain,
            objective_status=str(e.get("objective_status") or ""),
            restart_eligible=_compute_restart_eligible(
                subsystem=subsystem,
                lifecycle_policy=lifecycle_policy,
                circuit_state=circuit_state,
                restart_budget_remaining=budget,
                outcome_uncertain=outcome_uncertain,
                command=cmd,
            ),
            command=cmd,
            source="spawn-ledger",
            spawner_pid=e.get("spawner_pid"),
            spawner_create=e.get("spawner_create"),
            pgid_leader_birth=pgid_leader_birth,
        ))
    return records


def _collect_gateway_state(home: Path, installed_release: str) -> Optional[dict[str, Any]]:
    data = _read_json_safe(home / "gateway_state.json")
    if not isinstance(data, dict):
        return None
    pid = data.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return None
    create_time = data.get("create_time")
    if create_time is None and isinstance(data.get("started_at"), (int, float)):
        create_time = float(data["started_at"])
    host_start = data.get("process_start_time") or data.get("start_time")
    live = _probe_live_process(pid)
    alive, stale_reason = _verify_incarnation(
        live,
        create_time=create_time,
        host_start_time=int(host_start) if isinstance(host_start, (int, float)) else None,
        pid=pid,
    )
    gw_state = str(data.get("gateway_state") or "")
    desired_stopped = data.get("desired_state") == "stopped" or gw_state == "stopped"
    stale = not alive and not desired_stopped
    if not alive and desired_stopped:
        stale_reason = ""
    recorded_health = ""
    if gw_state == "startup_failed":
        recorded_health = "failed_init"
    elif gw_state in ("degraded", "draining"):
        recorded_health = gw_state
    health = _compute_health(
        alive=alive, stale=stale, orphan=False,
        circuit_state="closed", recorded_health=recorded_health,
    )
    resolved_release = str(data.get("resolved_release") or data.get("project_root") or "")
    if resolved_release:
        with suppress(OSError):
            resolved_release = os.path.realpath(resolved_release)
    drift = _compute_release_drift(resolved_release, installed_release, "gateway")
    cmd = (live.get("command") if live and alive else "") or str(data.get("argv") or "hermes gateway run")
    descendants = (
        _collect_verified_descendants(
            pid,
            live.get("pgid") if live else None,
            live.get("create_time") if live and live.get("pgid") == pid else None,
            live.get("create_time") if live else None,
        )
        if alive else []
    )
    return _make_record(
        proc_id=f"gw:{pid}",
        pid=pid,
        ppid=live.get("ppid") if live and alive else None,
        pgid=live.get("pgid") if live and alive else None,
        create_time=create_time if create_time is not None else (live.get("create_time") if live and alive else None),
        profile=str(data.get("profile") or ""),
        hermes_home=str(home),
        subsystem="gateway",
        lifecycle_policy="persistent",
        ownership_mode="shared",
        alive=alive,
        orphan=False,
        stale=stale,
        stale_reason=stale_reason,
        health=health,
        failure_reason=str(data.get("error_message") or data.get("exit_reason") or ""),
        cpu_percent=live.get("cpu_percent") if live and alive else None,
        rss_bytes=live.get("rss_bytes") if live and alive else None,
        uptime_s=live.get("uptime_s") if live and alive else None,
        resolved_release=resolved_release,
        installed_release=installed_release,
        release_drift=drift,
        descendants=descendants,
        objective_status=gw_state,
        restart_eligible=_compute_restart_eligible(
            subsystem="gateway",
            lifecycle_policy="persistent",
            circuit_state="closed",
            restart_budget_remaining=None,
            outcome_uncertain=False,
            command=cmd,
        ),
        command=cmd,
        source="gateway_state",
        host_start_time=int(host_start) if isinstance(host_start, (int, float)) else None,
    )


def _collect_process_registry(home: Path, installed_release: str) -> list[dict[str, Any]]:
    data = _read_json_safe(home / "processes.json")
    if not data:
        return []
    items = data.values() if isinstance(data, dict) else (data if isinstance(data, list) else [])
    records: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        proc_id = str(item.get("id") or "")
        if not proc_id:
            continue
        pid = item.get("pid")
        exited = bool(item.get("exited", False))
        started_at = item.get("started_at")
        host_start = item.get("host_start_time")
        live = _probe_live_process(pid) if isinstance(pid, int) and pid > 0 and not exited else None
        alive, stale_reason = (
            _verify_incarnation(
                live,
                create_time=float(started_at) if started_at else None,
                host_start_time=int(host_start) if host_start is not None else None,
                pid=pid,
            )
            if not exited and isinstance(pid, int) and pid > 0
            else (False, "")
        )
        stale = (not exited) and (not alive)
        persist = bool(item.get("persist_on_release", False))
        lifecycle_policy = "detached" if (persist or item.get("detached")) else "session-scoped"
        health = _compute_health(
            alive=alive, stale=stale, orphan=False,
            circuit_state="closed", recorded_health="",
        )
        cmd = (live.get("command") if live and alive else "") or str(item.get("command") or "")
        descendants = (
            _collect_verified_descendants(pid, live.get("pgid"), None, live.get("create_time"))
            if alive and live and isinstance(pid, int) else []
        )
        records.append(_make_record(
            proc_id=proc_id,
            pid=pid if isinstance(pid, int) else None,
            ppid=live.get("ppid") if live and alive else None,
            pgid=live.get("pgid") if live and alive else None,
            create_time=float(started_at) if started_at else None,
            hermes_home=str(home),
            session=str(item.get("session_key") or item.get("parent_session_id") or ""),
            worker=str(item.get("owner_task_id") or ""),
            subsystem="terminal",
            lifecycle_policy=lifecycle_policy,
            ownership_mode="exclusive",
            alive=alive,
            orphan=False,
            stale=stale,
            stale_reason=stale_reason,
            health=health,
            cpu_percent=live.get("cpu_percent") if live and alive else None,
            rss_bytes=live.get("rss_bytes") if live and alive else None,
            uptime_s=live.get("uptime_s") if live and alive else None,
            installed_release=installed_release,
            descendants=descendants,
            command=cmd,
            source="processes.json",
            host_start_time=int(host_start) if isinstance(host_start, (int, float)) else None,
        ))
    return records


def _collect_delegations(home: Path, installed_release: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for db_name in ("coordination.db", "state.db"):
        db_path = home / db_name
        if not db_path.is_file():
            continue
        conn = None
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
            conn.row_factory = sqlite3.Row
            tables = {
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='async_delegations'"
                ).fetchall()
            }
            if "async_delegations" not in tables:
                continue
            rows = conn.execute(
                "SELECT delegation_id, origin_session, parent_session_id, state, "
                "dispatched_at, owner_pid, owner_started_at, delivery_state "
                "FROM async_delegations"
            ).fetchall()
            for row in rows:
                did = str(row["delegation_id"] or "")
                if not did or did in seen_ids:
                    continue
                state = str(row["state"] or "").lower()
                if state not in _LIVE_DELEGATION_STATES:
                    continue
                seen_ids.add(did)
                pid = row["owner_pid"]
                owner_started = row["owner_started_at"]
                live = _probe_live_process(pid) if isinstance(pid, int) and pid > 0 else None
                alive, stale_reason = _verify_incarnation(
                    live,
                    create_time=float(owner_started) if isinstance(owner_started, float) else None,
                    host_start_time=int(owner_started) if isinstance(owner_started, int) else None,
                    pid=pid if isinstance(pid, int) else None,
                )
                stale = not alive
                health = _compute_health(
                    alive=alive, stale=stale, orphan=False,
                    circuit_state="closed", recorded_health="",
                )
                proc_id = did if did.startswith("deleg_") else f"deleg_{did}"
                records.append(_make_record(
                    proc_id=proc_id,
                    pid=pid if isinstance(pid, int) else None,
                    ppid=live.get("ppid") if live and alive else None,
                    pgid=live.get("pgid") if live and alive else None,
                    create_time=live.get("create_time") if live and alive else None,
                    hermes_home=str(home),
                    session=str(row["parent_session_id"] or row["origin_session"] or ""),
                    worker=did,
                    subsystem="delegation",
                    lifecycle_policy="session-scoped",
                    ownership_mode="isolated",
                    alive=alive,
                    orphan=False,
                    stale=stale,
                    stale_reason=stale_reason or ("owner_dead" if stale else ""),
                    health=health,
                    cpu_percent=live.get("cpu_percent") if live and alive else None,
                    rss_bytes=live.get("rss_bytes") if live and alive else None,
                    uptime_s=live.get("uptime_s") if live and alive else None,
                    installed_release=installed_release,
                    objective_status=state,
                    command=(live.get("command") if live and alive else ""),
                    source=db_name,
                ))
        except sqlite3.Error:
            logger.debug("Failed reading async_delegations from %s", db_path, exc_info=True)
        finally:
            if conn is not None:
                with suppress(Exception):
                    conn.close()
    return records


def _collect_tmux_watchers(home: Path, installed_release: str) -> list[dict[str, Any]]:
    sessions_dir = home / "cache" / "hermes-tmux" / "sessions"
    if not sessions_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for watch_file in sorted(sessions_dir.glob("*/watch.pid")):
        session_name = watch_file.parent.name
        try:
            raw = watch_file.read_text(encoding="utf-8-sig").strip()
        except OSError:
            continue
        if not raw:
            continue
        pid: Optional[int] = None
        create_time: Optional[float] = None
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
                pid = int(parsed["pid"]) if parsed.get("pid") is not None else None
                create_time = float(parsed["create_time"]) if parsed.get("create_time") is not None else None
            except (ValueError, TypeError, KeyError):
                continue
        else:
            try:
                pid = int(raw)
            except ValueError:
                continue
        if not isinstance(pid, int) or pid <= 0:
            continue
        live = _probe_live_process(pid)
        cmd = (live.get("command") if live else "") or ""
        argv_verified = ("hermes-tmux" in cmd) or ("tmux" in cmd and "watch" in cmd)
        if create_time is not None:
            alive, stale_reason = _verify_incarnation(live, create_time=create_time, pid=pid)
            if alive and cmd and not argv_verified:
                alive = False
                stale_reason = "pid_reused"
        else:
            # No birth recorded: require explicit argv verification; never infer from PID alone.
            alive = bool(live is not None and argv_verified)
            stale_reason = "" if alive else ("unverified_identity" if live is not None else "process_dead")
        stale = not alive
        health = _compute_health(
            alive=alive, stale=stale, orphan=False,
            circuit_state="closed", recorded_health="",
        )
        records.append(_make_record(
            proc_id=f"tmux:{session_name}:{pid}",
            pid=pid,
            ppid=live.get("ppid") if live and alive else None,
            pgid=live.get("pgid") if live and alive else None,
            create_time=create_time,
            hermes_home=str(home),
            session=session_name,
            subsystem="tmux",
            lifecycle_policy="detached",
            ownership_mode="exclusive",
            alive=alive,
            orphan=False,
            stale=stale,
            stale_reason=stale_reason,
            health=health,
            cpu_percent=live.get("cpu_percent") if live and alive else None,
            rss_bytes=live.get("rss_bytes") if live and alive else None,
            uptime_s=live.get("uptime_s") if live and alive else None,
            installed_release=installed_release,
            command=cmd,
            source="tmux-watch",
        ))
    return records


def _collect_all_internal(
    *,
    hermes_home: Optional[Path | str] = None,
    installed_release: Optional[str] = None,
) -> list[dict[str, Any]]:
    home = _resolve_hermes_home(hermes_home)
    inst_rel = _resolve_installed_release(installed_release)
    token = _TREE_SNAPSHOT.set(_build_tree_snapshot())
    try:
        ledger_recs = _collect_ledger(home, inst_rel)
        gw_rec = _collect_gateway_state(home, inst_rel)
        proc_recs = _collect_process_registry(home, inst_rel)
        deleg_recs = _collect_delegations(home, inst_rel)
        tmux_recs = _collect_tmux_watchers(home, inst_rel)
    finally:
        _TREE_SNAPSHOT.reset(token)

    by_id: dict[str, dict[str, Any]] = {}
    for rec in ledger_recs:
        by_id[rec["id"]] = rec
    if gw_rec is not None:
        existing = by_id.get(gw_rec["id"])
        if existing is not None:
            # Merge gateway_state details into the ledger gateway record
            if not existing["resolved_release"] and gw_rec["resolved_release"]:
                existing["resolved_release"] = gw_rec["resolved_release"]
                existing["release_drift"] = gw_rec["release_drift"]
            if gw_rec["health"] in ("failed_init", "degraded", "draining"):
                existing["health"] = gw_rec["health"]
            if gw_rec["failure_reason"] and not existing["failure_reason"]:
                existing["failure_reason"] = gw_rec["failure_reason"]
            existing["ownership_mode"] = existing["ownership_mode"] or "shared"
        else:
            by_id[gw_rec["id"]] = gw_rec
    for rec in proc_recs + deleg_recs + tmux_recs:
        by_id.setdefault(rec["id"], rec)

    records = list(by_id.values())
    records.sort(key=lambda r: (not r["alive"], r["subsystem"], r["pid"] or 0, r["id"]))
    return records


def list_processes(
    *,
    hermes_home: Optional[Path | str] = None,
    orphans_only: bool = False,
    installed_release: Optional[str] = None,
) -> dict[str, Any]:
    """Return the unified Hermes process inventory matching the ``hermes ps --json`` contract."""
    home = _resolve_hermes_home(hermes_home)
    records = _collect_all_internal(hermes_home=home, installed_release=installed_release)
    if orphans_only:
        records = [r for r in records if r["orphan"]]
    public = [_strip_internal(r) for r in records]
    claims: list[dict[str, Any]] = []
    try:
        from hermes_cli.coordination import active_claims_ro
        claims = active_claims_ro(hermes_home=home)
    except Exception:
        claims = []
    summary = {
        "total": len(public),
        "alive": sum(1 for r in public if r["alive"]),
        "exited": sum(1 for r in public if not r["alive"] and not r["stale"]),
        "orphans": sum(1 for r in public if r["orphan"]),
        "stale": sum(1 for r in public if r["stale"]),
        "unhealthy": sum(1 for r in public if r["alive"] and r["health"] in _UNHEALTHY_STATES),
        "release_drift": sum(1 for r in public if r["release_drift"]),
        "claims": len(claims),
    }
    return {
        "generated_at": time.time(),
        "host": socket.gethostname(),
        "hermes_home": str(home),
        "summary": summary,
        "processes": public,
        "claims": claims,
    }


def inspect_process(
    proc_id: str,
    *,
    hermes_home: Optional[Path | str] = None,
    installed_release: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Return detailed JSON record for *proc_id* (exact id or unique PID), else None."""
    records = _collect_all_internal(hermes_home=hermes_home, installed_release=installed_release)
    for r in records:
        if r["id"] == proc_id:
            return _strip_internal(r)
    if proc_id.isdigit():
        target_pid = int(proc_id)
        matches = [r for r in records if r["pid"] == target_pid]
        if len(matches) == 1:
            return _strip_internal(matches[0])
    return None


def _birth_verified_terminate(
    pid: int,
    *,
    create_time: Optional[float],
    boot_start_val: Optional[float] = None,
    boot_id: Optional[str] = None,
    host_start_time: Optional[int] = None,
    force: bool = False,
    timeout: float = 5.0,
) -> tuple[bool, str]:
    """Terminate *pid* only after verifying its birth identity. Returns (ok, reason/signal)."""
    live = _probe_live_process(pid)
    if live is None:
        return True, "already_exited"
    ok, reason = _verify_incarnation(
        live,
        create_time=create_time,
        boot_start_val=boot_start_val,
        boot_id=boot_id,
        host_start_time=host_start_time,
        pid=pid,
    )
    if not ok:
        return False, reason
    sig_used = "SIGKILL" if force else "SIGTERM"
    try:
        if os.name == "nt":
            import psutil
            proc = psutil.Process(pid)
            proc.kill() if force else proc.terminate()
            proc.wait(timeout=max(0.1, float(timeout)))
            return True, sig_used
        os.kill(pid, signal.SIGKILL if force else signal.SIGTERM)
    except ProcessLookupError:
        return True, "already_exited"
    except OSError as exc:
        return False, str(exc)

    deadline = time.monotonic() + max(0.0, float(timeout))
    while time.monotonic() < deadline:
        if _probe_live_process(pid) is None:
            return True, sig_used
        time.sleep(0.05)

    if not force:
        # Escalate to SIGKILL only if still the exact same incarnation
        live_after = _probe_live_process(pid)
        if live_after is None:
            return True, sig_used
        still_same, _ = _verify_incarnation(
            live_after, create_time=create_time, boot_start_val=boot_start_val, boot_id=boot_id, pid=pid,
        )
        if still_same:
            with suppress(OSError):
                os.kill(pid, signal.SIGKILL)
            kill_deadline = time.monotonic() + 2.0
            while time.monotonic() < kill_deadline:
                if _probe_live_process(pid) is None:
                    return True, "SIGKILL"
                time.sleep(0.05)
    return _probe_live_process(pid) is None, "timeout"


def stop_process(
    proc_id: str,
    *,
    force: bool = False,
    timeout: float = 5.0,
    hermes_home: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Safely stop *proc_id* (birth-verified SIGTERM -> bounded SIGKILL; drains shared services)."""
    home = _resolve_hermes_home(hermes_home)
    all_recs = _collect_all_internal(hermes_home=home)
    rec = next((r for r in all_recs if r["id"] == proc_id), None)
    if rec is None and proc_id.isdigit():
        target_pid = int(proc_id)
        matches = [r for r in all_recs if r["pid"] == target_pid]
        if len(matches) == 1:
            rec = matches[0]
    if rec is None:
        return {"ok": False, "id": proc_id, "error": "not_found"}
    if not rec["alive"]:
        return {
            "ok": True,
            "id": rec["id"],
            "pid": rec["pid"],
            "already_exited": True,
            "outcome_uncertain": rec["outcome_uncertain"],
        }
    pid = rec["pid"]
    if not isinstance(pid, int) or pid <= 0:
        return {"ok": False, "id": rec["id"], "error": "no_pid", "outcome_uncertain": rec["outcome_uncertain"]}

    # Drain shared services before signalling (best-effort, preserves outcome_uncertain)
    drained = False
    if rec["ownership_mode"] == "shared" or rec["subsystem"] in ("gateway", "dashboard"):
        drained = True
        _pi.update_ledger_entry(
            pid, rec["create_time"], {"health": "draining"},
            ledger_path=home / _pi.LEDGER_FILENAME,
        )

    ok, detail = _birth_verified_terminate(
        pid,
        create_time=rec["create_time"],
        boot_start_val=rec["boot_start"],
        boot_id=rec["boot_id"],
        host_start_time=rec.get("_host_start_time"),
        force=force,
        timeout=timeout,
    )
    if ok and rec["outcome_uncertain"]:
        _pi.update_ledger_entry(
            pid, rec["create_time"], {"outcome_uncertain": True},
            ledger_path=home / _pi.LEDGER_FILENAME,
        )
    return {
        "ok": ok,
        "id": rec["id"],
        "pid": pid,
        "stopped": ok,
        "drained": drained,
        "signal": detail if ok else "",
        "error": "" if ok else detail,
        "outcome_uncertain": rec["outcome_uncertain"],
    }


def _is_replacement_candidate(candidate: dict[str, Any], old_rec: dict[str, Any]) -> bool:
    """True when *candidate* represents a fresh incarnation replacing *old_rec*."""
    if candidate.get("subsystem") != old_rec.get("subsystem"):
        return False
    if old_rec.get("subsystem") == "mcp" and candidate.get("worker") != old_rec.get("worker"):
        return False
    old_pid = old_rec.get("pid")
    new_pid = candidate.get("pid")
    if not isinstance(new_pid, int) or new_pid <= 0:
        return False
    if new_pid != old_pid:
        return True
    old_ct = old_rec.get("create_time")
    new_ct = candidate.get("create_time")
    if old_ct is not None and new_ct is not None and abs(float(new_ct) - float(old_ct)) >= 2.0:
        return True
    return False


def _wait_for_restart_readiness(
    *,
    home: Path,
    old_rec: dict[str, Any],
    exit_timeout: float,
    wait_timeout: float,
    poll_interval: float = 0.25,
) -> dict[str, Any]:
    """Wait for the old incarnation to exit and a healthy replacement to register."""
    old_pid = old_rec.get("pid")
    if isinstance(old_pid, int) and old_pid > 0:
        exit_deadline = time.monotonic() + max(0.1, float(exit_timeout))
        while True:
            live = _probe_live_process(old_pid)
            still_old, _ = _verify_incarnation(
                live,
                create_time=old_rec.get("create_time"),
                boot_start_val=old_rec.get("boot_start"),
                boot_id=old_rec.get("boot_id"),
                host_start_time=old_rec.get("_host_start_time"),
                pid=old_pid,
            )
            if not still_old:
                break
            if time.monotonic() >= exit_deadline:
                if old_rec.get("subsystem") == "gateway":
                    gw_data = _read_json_safe(home / "gateway_state.json") or {}
                    gw_state = str(gw_data.get("gateway_state") or "")
                    if gw_state == "draining":
                        return {
                            "ok": False,
                            "ready": False,
                            "old_pid": old_pid,
                            "new_pid": None,
                            "replacement_id": "",
                            "error": "draining",
                            "detail": (
                                f"Gateway {old_rec['id']} (pid={old_pid}) is still draining "
                                f"after {exit_timeout:.1f}s."
                            ),
                            "actionable_hint": (
                                "In-flight turns are still draining; wait for drain to finish "
                                "or inspect active runs before retrying."
                            ),
                        }
                    if gw_data.get("restart_requested"):
                        return {
                            "ok": False,
                            "ready": False,
                            "old_pid": old_pid,
                            "new_pid": None,
                            "replacement_id": "",
                            "error": "restart_deferred",
                            "detail": (
                                f"Gateway {old_rec['id']} (pid={old_pid}) deferred restart "
                                f"(restart_requested=true) after {exit_timeout:.1f}s."
                            ),
                            "actionable_hint": (
                                "Gateway accepted the restart request and will restart once idle."
                            ),
                        }
                return {
                    "ok": False,
                    "ready": False,
                    "old_pid": old_pid,
                    "new_pid": None,
                    "replacement_id": "",
                    "error": "old_process_still_running",
                    "detail": (
                        f"Process {old_rec['id']} (pid={old_pid}) did not exit within "
                        f"{exit_timeout:.1f}s after restart signal."
                    ),
                    "actionable_hint": (
                        "Check if the process is draining an active turn or wedged; "
                        "inspect logs or retry with stop/restart."
                    ),
                }
            time.sleep(min(poll_interval, max(0.05, exit_deadline - time.monotonic())))

    wait_deadline = time.monotonic() + max(0.1, float(wait_timeout))
    last_candidate: Optional[dict[str, Any]] = None
    while True:
        records = _collect_all_internal(hermes_home=home)
        for cand in records:
            if not _is_replacement_candidate(cand, old_rec):
                continue
            last_candidate = cand
            health = cand.get("health") or ""
            obj_status = cand.get("objective_status") or ""
            if health in ("failed_init", "circuit_open", "unhealthy"):
                reason = cand.get("failure_reason") or health
                return {
                    "ok": False,
                    "ready": False,
                    "old_pid": old_pid,
                    "new_pid": cand.get("pid"),
                    "replacement_id": cand.get("id", ""),
                    "health": health,
                    "failure_reason": cand.get("failure_reason", ""),
                    "error": "startup_failed",
                    "detail": (
                        f"Replacement {cand.get('id')} (pid={cand.get('pid')}) reported "
                        f"{health}: {reason}."
                    ),
                    "actionable_hint": "Inspect gateway/MCP logs and fix the startup error before retrying.",
                }
            if cand.get("alive") and health == "healthy":
                if cand.get("subsystem") == "gateway" and obj_status == "starting":
                    continue
                return {
                    "ok": True,
                    "ready": True,
                    "old_pid": old_pid,
                    "new_pid": cand["pid"],
                    "replacement_id": cand["id"],
                    "health": health,
                }
        if time.monotonic() >= wait_deadline:
            break
        time.sleep(min(poll_interval, max(0.05, wait_deadline - time.monotonic())))

    if last_candidate is not None and last_candidate.get("alive") and (last_candidate.get("objective_status") or "") == "starting":
        return {
            "ok": False,
            "ready": False,
            "old_pid": old_pid,
            "new_pid": last_candidate.get("pid"),
            "replacement_id": last_candidate.get("id", ""),
            "health": last_candidate.get("health", "healthy"),
            "error": "startup_not_ready",
            "detail": (
                f"Replacement {last_candidate.get('id')} (pid={last_candidate.get('pid')}) "
                f"is alive but still in 'starting' state after {wait_timeout:.1f}s."
            ),
            "actionable_hint": "Check gateway logs for slow platform/MCP initialization.",
        }

    if last_candidate is not None and not last_candidate.get("alive"):
        reason = last_candidate.get("failure_reason") or last_candidate.get("stale_reason") or "exited"
        return {
            "ok": False,
            "ready": False,
            "old_pid": old_pid,
            "new_pid": last_candidate.get("pid"),
            "replacement_id": last_candidate.get("id", ""),
            "health": last_candidate.get("health", "exited"),
            "failure_reason": last_candidate.get("failure_reason", ""),
            "error": "replacement_exited",
            "detail": (
                f"Replacement {last_candidate.get('id')} (pid={last_candidate.get('pid')}) "
                f"exited before becoming ready ({reason})."
            ),
            "actionable_hint": "Check supervisor status and gateway/MCP logs for crash details.",
        }

    return {
        "ok": False,
        "ready": False,
        "old_pid": old_pid,
        "new_pid": last_candidate.get("pid") if last_candidate else None,
        "replacement_id": last_candidate.get("id", "") if last_candidate else "",
        "error": "replacement_not_started",
        "detail": (
            f"Old process {old_rec['id']} (pid={old_pid}) exited, but no healthy replacement "
            f"registered within {wait_timeout:.1f}s."
        ),
        "actionable_hint": (
            "Verify the supervisor (launchd/systemd/gateway) is loaded and running, "
            "then run `hermes ps` to check inventory."
        ),
    }


def restart_process(
    proc_id: str,
    *,
    force: bool = False,
    timeout: float = 5.0,
    wait: bool = True,
    wait_timeout: Optional[float] = None,
    hermes_home: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Safely restart an eligible process, enforcing circuit breaker & restart budget."""
    home = _resolve_hermes_home(hermes_home)
    all_recs = _collect_all_internal(hermes_home=home)
    rec = next((r for r in all_recs if r["id"] == proc_id), None)
    if rec is None and proc_id.isdigit():
        target_pid = int(proc_id)
        matches = [r for r in all_recs if r["pid"] == target_pid]
        if len(matches) == 1:
            rec = matches[0]
    if rec is None:
        return {"ok": False, "id": proc_id, "error": "not_found"}
    if rec["outcome_uncertain"] and not force:
        return {
            "ok": False,
            "id": rec["id"],
            "error": "outcome_uncertain_requires_force",
            "outcome_uncertain": True,
            "circuit_state": rec["circuit_state"],
        }
    if rec["circuit_state"] == "open" and not force:
        return {
            "ok": False,
            "id": rec["id"],
            "error": "circuit_open",
            "circuit_state": "open",
            "restart_budget_remaining": rec["restart_budget_remaining"],
        }
    budget = rec["restart_budget_remaining"]
    if budget is not None and budget <= 0 and not force:
        return {
            "ok": False,
            "id": rec["id"],
            "error": "restart_budget_exhausted",
            "circuit_state": "open",
            "restart_budget_remaining": 0,
        }
    if not rec["restart_eligible"] and not force:
        return {
            "ok": False,
            "id": rec["id"],
            "error": "not_restart_eligible",
        }

    # Verify a live supervisor/spawner exists to actually respawn the process.
    respawn_mode = ""
    if rec["subsystem"] == "mcp":
        sp_pid = rec.get("_spawner_pid")
        sp_ct = rec.get("_spawner_create")
        if isinstance(sp_pid, int) and sp_pid > 0:
            sp_live = _probe_live_process(sp_pid)
            sp_ok, _ = _verify_incarnation(sp_live, create_time=sp_ct, pid=sp_pid)
            if sp_ok:
                respawn_mode = "supervisor_respawn"
        if not respawn_mode:
            return {"ok": False, "id": rec["id"], "error": "no_live_supervisor"}
    elif rec["subsystem"] == "gateway":
        sigusr1 = getattr(signal, "SIGUSR1", None)
        if os.name == "posix" and sigusr1 is not None and rec["alive"] and isinstance(rec["pid"], int):
            live = _probe_live_process(rec["pid"])
            ok, reason = _verify_incarnation(
                live, create_time=rec["create_time"], boot_start_val=rec["boot_start"],
                boot_id=rec["boot_id"], host_start_time=rec.get("_host_start_time"), pid=rec["pid"],
            )
            if not ok:
                return {"ok": False, "id": rec["id"], "error": reason}
            try:
                os.kill(rec["pid"], sigusr1)
                respawn_mode = "gateway_sigusr1"
            except OSError as exc:
                return {"ok": False, "id": rec["id"], "error": str(exc)}
        else:
            return {"ok": False, "id": rec["id"], "error": "no_supervisor_for_gateway"}
    else:
        return {"ok": False, "id": rec["id"], "error": "no_live_supervisor"}

    if rec["subsystem"] == "mcp" and rec["alive"]:
        stop_res = stop_process(rec["id"], force=force, timeout=timeout, hermes_home=home)
        if not stop_res.get("ok"):
            return {
                "ok": False,
                "id": rec["id"],
                "error": f"stop_failed: {stop_res.get('error')}",
                "outcome_uncertain": rec["outcome_uncertain"],
            }

    history = list(rec.get("restart_history") or [])
    history.append({"ts": time.time(), "reason": "manual_restart", "exit_code": None, "signal": None})
    new_budget = max(0, budget - 1) if isinstance(budget, int) else None
    new_circuit = "open" if new_budget == 0 else ("half_open" if rec["circuit_state"] == "open" else "closed")
    if isinstance(rec["pid"], int) and rec["pid"] > 0:
        _pi.update_ledger_entry(
            rec["pid"],
            rec["create_time"],
            {
                "restart_history": history,
                "restart_budget_remaining": new_budget,
                "circuit_state": new_circuit,
            },
            ledger_path=home / _pi.LEDGER_FILENAME,
        )
    if not wait:
        return {
            "ok": True,
            "id": rec["id"],
            "pid": rec["pid"],
            "old_pid": rec["pid"],
            "new_pid": None,
            "replacement_id": "",
            "restarted": True,
            "ready": None,
            "circuit_state": new_circuit,
            "restart_budget_remaining": new_budget,
            "outcome_uncertain": rec["outcome_uncertain"],
        }

    eff_wait = float(wait_timeout) if wait_timeout is not None else max(float(timeout), _DEFAULT_RESTART_WAIT_TIMEOUT)
    readiness = _wait_for_restart_readiness(
        home=home,
        old_rec=rec,
        exit_timeout=max(float(timeout), 5.0),
        wait_timeout=eff_wait,
    )
    result = {
        "ok": bool(readiness.get("ok")),
        "id": rec["id"],
        "pid": readiness.get("new_pid") or rec["pid"],
        "old_pid": rec["pid"],
        "new_pid": readiness.get("new_pid"),
        "replacement_id": readiness.get("replacement_id", ""),
        "restarted": bool(readiness.get("ok")),
        "ready": bool(readiness.get("ready")),
        "circuit_state": new_circuit,
        "restart_budget_remaining": new_budget,
        "outcome_uncertain": rec["outcome_uncertain"],
    }
    for extra_key in ("error", "detail", "actionable_hint", "health", "failure_reason"):
        if extra_key in readiness:
            result[extra_key] = readiness[extra_key]
    return result


def _reconcile_stale_stores(home: Path, stale_records: list[dict[str, Any]]) -> list[str]:
    reconciled: list[str] = []
    if not stale_records:
        return reconciled
    stale_ids = {r["id"] for r in stale_records}

    # 1. Spawn ledger: prune dead / reused entries
    ledger_path = home / _pi.LEDGER_FILENAME
    if ledger_path.is_file():
        with _pi._LEDGER_LOCK, ExitStack() as held:
            with suppress(Exception):
                from hermes_cli.active_sessions import _FileLock
                held.enter_context(_FileLock(ledger_path.with_name(ledger_path.name + ".lock"), timeout=2.0))
            entries = _pi._read_ledger(ledger_path)
            if isinstance(entries, list):
                kept = [
                    e for e in entries
                    if isinstance(e.get("pid"), int) and _pi.entry_still_running(e)
                ]
                if len(kept) != len(entries):
                    with suppress(OSError):
                        atomic_json_write(ledger_path, kept, mode=0o600, ensure_ascii=True)
                        for r in stale_records:
                            if r.get("_source") == "spawn-ledger":
                                reconciled.append(r["id"])

    # 2. processes.json: mark stale running entries as exited/lost
    procs_path = home / "processes.json"
    if procs_path.is_file():
        with ExitStack() as held:
            with suppress(Exception):
                from hermes_cli.active_sessions import _FileLock
                held.enter_context(_FileLock(procs_path.with_name(procs_path.name + ".lock"), timeout=2.0))
            data = _read_json_safe(procs_path)
            if isinstance(data, dict):
                changed = False
                for key, item in data.items():
                    if isinstance(item, dict) and not item.get("exited") and (
                        item.get("id") in stale_ids or key in stale_ids
                    ):
                        item["exited"] = True
                        item["completion_reason"] = "lost"
                        item["termination_source"] = "reap_reconcile"
                        item["exited_at"] = item.get("exited_at") or time.time()
                        changed = True
                        reconciled.append(str(item.get("id") or key))
                if changed:
                    with suppress(OSError):
                        atomic_json_write(procs_path, data, mode=0o600, ensure_ascii=True)

    # 3. gateway_state.json: mark stale gateway as stopped if its PID is dead/reused
    gw_path = home / "gateway_state.json"
    if gw_path.is_file():
        with ExitStack() as held:
            with suppress(Exception):
                from hermes_cli.active_sessions import _FileLock
                held.enter_context(_FileLock(gw_path.with_name(gw_path.name + ".lock"), timeout=2.0))
            gw = _read_json_safe(gw_path)
            if isinstance(gw, dict) and isinstance(gw.get("pid"), int) and f"gw:{gw['pid']}" in stale_ids:
                gw["gateway_state"] = "stopped"
                gw["exit_reason"] = gw.get("exit_reason") or "stale_reconciled"
                with suppress(OSError):
                    atomic_json_write(gw_path, gw, mode=0o600, ensure_ascii=True)
                    reconciled.append(f"gw:{gw['pid']}")

    # 4. hermes-tmux watch.pid: remove stale pid files
    tmux_sessions = home / "cache" / "hermes-tmux" / "sessions"
    if tmux_sessions.is_dir():
        for watch_file in tmux_sessions.glob("*/watch.pid"):
            session_name = watch_file.parent.name
            if any(sid.startswith(f"tmux:{session_name}:") for sid in stale_ids):
                with suppress(OSError):
                    watch_file.unlink()
                    for sid in stale_ids:
                        if sid.startswith(f"tmux:{session_name}:"):
                            reconciled.append(sid)

    return sorted(set(reconciled))


def reap_processes(
    *,
    apply: bool = False,
    hermes_home: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Dry-run by default; with ``apply=True``, reap verified orphans and reconcile stale entries."""
    home = _resolve_hermes_home(hermes_home)
    records = _collect_all_internal(hermes_home=home)
    orphans = [r for r in records if r["orphan"] and r["alive"]]
    stale = [r for r in records if r["stale"]]

    if not apply:
        return {
            "applied": False,
            "would_reap": [_strip_internal(r) for r in orphans],
            "would_reconcile": [_strip_internal(r) for r in stale],
        }

    reaped: list[str] = []
    failed: list[dict[str, str]] = []
    for r in orphans:
        pid = r["pid"]
        if not isinstance(pid, int) or pid <= 0:
            continue
        ok, detail = _birth_verified_terminate(
            pid,
            create_time=r["create_time"],
            boot_start_val=r["boot_start"],
            boot_id=r["boot_id"],
            force=False,
            timeout=2.0,
        )
        if ok:
            reaped.append(r["id"])
        else:
            failed.append({"id": r["id"], "error": detail})

    reconciled = _reconcile_stale_stores(home, stale)
    return {
        "applied": True,
        "reaped": reaped,
        "reconciled": reconciled,
        "failed": failed,
    }
