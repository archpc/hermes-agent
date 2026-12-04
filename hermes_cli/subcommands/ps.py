"""``hermes ps``, ``inspect``, ``stop``, ``restart``, ``reap`` subcommands."""

from __future__ import annotations

import json
import time
from typing import Any

from hermes_cli.subcommands._shared import add_json_flag


def _format_bytes(rss: int | None) -> str:
    if rss is None:
        return "-"
    if rss < 1024:
        return f"{rss}B"
    if rss < 1024 * 1024:
        return f"{rss / 1024:.1f}K"
    return f"{rss / (1024 * 1024):.1f}M"


def _format_uptime(uptime_s: float | None) -> str:
    if uptime_s is None:
        return "-"
    secs = int(uptime_s)
    if secs < 60:
        return f"{secs}s"
    if secs < 3600:
        return f"{secs // 60}m{secs % 60:02d}s"
    return f"{secs // 3600}h{(secs % 3600) // 60:02d}m"


def _render_claims_lines(claims: list[dict[str, Any]]) -> list[str]:
    lines = [f"Active claims ({len(claims)}):"]
    if not claims:
        lines.append("  (none)")
        return lines
    lines.append(f"  {'KIND':<12} {'OWNER':<22} {'PID':<8} {'STATUS':<16} RESOURCE")
    for cl in claims:
        status = cl.get("liveness") or ("live" if cl.get("live") else "stale")
        pid_str = str(cl.get("owner_pid") or "-")
        owner = str(cl.get("owner_session") or "")[:22]
        kind = str(cl.get("kind") or "")[:12]
        key = str(cl.get("resource_key") or "")
        lines.append(f"  {kind:<12} {owner:<22} {pid_str:<8} {status:<16} {key}")
    return lines


def _render_ps_text(snapshot: dict[str, Any], *, tree: bool = False, claims_only: bool = False) -> str:
    claims = snapshot.get("claims") or []
    if claims_only:
        return "\n".join(_render_claims_lines(claims))
    summary = snapshot.get("summary", {})
    procs = snapshot.get("processes", [])
    lines = [
        f"Hermes processes ({snapshot.get('hermes_home', '')}): "
        f"total={summary.get('total', 0)} alive={summary.get('alive', 0)} "
        f"exited={summary.get('exited', 0)} orphans={summary.get('orphans', 0)} "
        f"stale={summary.get('stale', 0)} unhealthy={summary.get('unhealthy', 0)} "
        f"drift={summary.get('release_drift', 0)}"
    ]
    if not procs:
        lines.append("  (none)")
    else:
        header = f"  {'ID':<22} {'PID':<8} {'SUBSYSTEM':<11} {'HEALTH':<13} {'RSS':<8} {'UPTIME':<9} COMMAND"
        lines.append(header)
        for p in procs:
            flags = []
            if p.get("orphan"):
                flags.append("orphan")
            if p.get("release_drift"):
                flags.append("drift")
            if p.get("outcome_uncertain"):
                flags.append("uncertain")
            flag_str = f" [{','.join(flags)}]" if flags else ""
            pid_str = str(p.get("pid") or "-")
            cmd = (p.get("command") or "")[:60]
            lines.append(
                f"  {p['id']:<22} {pid_str:<8} {p['subsystem']:<11} {p['health']:<13} "
                f"{_format_bytes(p.get('rss_bytes')):<8} {_format_uptime(p.get('uptime_s')):<9} {cmd}{flag_str}"
            )
            if tree and p.get("descendants"):
                lines.append(f"    └─ descendants: {', '.join(str(d) for d in p['descendants'])}")
    if claims:
        lines.append("")
        lines.extend(_render_claims_lines(claims))
    return "\n".join(lines)


def cmd_ps(args) -> int:
    from hermes_cli.process_manager import list_processes

    use_json = bool(getattr(args, "json", False))
    tree = bool(getattr(args, "tree", False))
    watch = bool(getattr(args, "watch", False))
    orphans = bool(getattr(args, "orphans", False))
    claims_only = bool(getattr(args, "claims", False))

    while True:
        snap = list_processes(orphans_only=orphans)
        if use_json:
            print(json.dumps(snap, indent=2))
        else:
            print(_render_ps_text(snap, tree=tree, claims_only=claims_only))
        if not watch:
            return 0
        try:
            time.sleep(2.0)
        except KeyboardInterrupt:
            return 0


def cmd_inspect(args) -> int:
    from hermes_cli.process_manager import inspect_process

    rec = inspect_process(args.id)
    use_json = bool(getattr(args, "json", False))
    if rec is None:
        if use_json:
            print(json.dumps({"error": "not_found", "id": args.id}))
        else:
            print(f"Process '{args.id}' not found.")
        return 1
    if use_json:
        print(json.dumps(rec, indent=2))
    else:
        for k, v in rec.items():
            print(f"{k}: {v}")
    return 0


def cmd_stop(args) -> int:
    from hermes_cli.process_manager import stop_process

    res = stop_process(
        args.id,
        force=bool(getattr(args, "force", False)),
        timeout=float(getattr(args, "timeout", 5.0)),
    )
    use_json = bool(getattr(args, "json", False))
    if use_json:
        print(json.dumps(res, indent=2))
    else:
        if res.get("ok"):
            print(f"Stopped {res.get('id')} (pid={res.get('pid')})")
        else:
            print(f"Failed to stop {args.id}: {res.get('error')}")
    return 0 if res.get("ok") else 1


def cmd_restart(args) -> int:
    from hermes_cli.process_manager import restart_process

    res = restart_process(
        args.id,
        force=bool(getattr(args, "force", False)),
        timeout=float(getattr(args, "timeout", 5.0)),
        wait=bool(getattr(args, "wait", True)),
        wait_timeout=getattr(args, "wait_timeout", None),
    )
    use_json = bool(getattr(args, "json", False))
    if use_json:
        print(json.dumps(res, indent=2))
    else:
        if res.get("ok"):
            if res.get("new_pid"):
                print(
                    f"Restarted {res.get('id')} -> {res.get('replacement_id') or res.get('new_pid')} "
                    f"(pid={res.get('new_pid')}, ready={res.get('ready')}, circuit={res.get('circuit_state')})"
                )
            else:
                print(f"Restarted {res.get('id')} (circuit={res.get('circuit_state')})")
        else:
            print(f"Failed to restart {args.id}: {res.get('error')}")
            if res.get("detail"):
                print(f"  Detail: {res['detail']}")
            if res.get("actionable_hint"):
                print(f"  Hint: {res['actionable_hint']}")
    return 0 if res.get("ok") else 1


def cmd_reap(args) -> int:
    from hermes_cli.process_manager import reap_processes

    res = reap_processes(apply=bool(getattr(args, "apply", False)))
    use_json = bool(getattr(args, "json", False))
    if use_json:
        print(json.dumps(res, indent=2))
    else:
        if not res.get("applied"):
            print(
                f"Dry-run: would_reap={len(res.get('would_reap', []))} "
                f"would_reconcile={len(res.get('would_reconcile', []))} (pass --apply to execute)"
            )
        else:
            print(
                f"Reaped={len(res.get('reaped', []))} "
                f"Reconciled={len(res.get('reconciled', []))} "
                f"Failed={len(res.get('failed', []))}"
            )
    return 0 if not res.get("failed") else 1


def build_ps_parsers(subparsers) -> None:
    """Attach ``ps``, ``inspect``, ``stop``, ``restart``, and ``reap`` subcommands."""
    ps_p = subparsers.add_parser("ps", help="List Hermes-owned processes")
    ps_p.add_argument("--tree", action="store_true", help="Show verified descendant PIDs")
    ps_p.add_argument("--watch", action="store_true", help="Poll and refresh every 2s")
    ps_p.add_argument("--orphans", action="store_true", help="Show only orphaned processes")
    ps_p.add_argument("--claims", action="store_true", help="Show active coordination resource claims")
    add_json_flag(ps_p, "Output process inventory as JSON")
    ps_p.set_defaults(func=cmd_ps)

    insp_p = subparsers.add_parser("inspect", help="Inspect a Hermes-owned process")
    insp_p.add_argument("id", help="Process ID (e.g. gw:1234, mcp:rea:5678, proc_..., deleg_...)")
    add_json_flag(insp_p, "Output process details as JSON")
    insp_p.set_defaults(func=cmd_inspect)

    stop_p = subparsers.add_parser("stop", help="Stop a Hermes-owned process safely")
    stop_p.add_argument("id", help="Process ID to stop")
    stop_p.add_argument("--force", action="store_true", help="Send SIGKILL immediately")
    stop_p.add_argument("--timeout", type=float, default=5.0, help="Graceful stop timeout in seconds")
    add_json_flag(stop_p, "Output stop result as JSON")
    stop_p.set_defaults(func=cmd_stop)

    rst_p = subparsers.add_parser("restart", help="Restart an eligible Hermes-owned process")
    rst_p.add_argument("id", help="Process ID to restart")
    rst_p.add_argument("--force", action="store_true", help="Bypass circuit breaker / outcome_uncertain guard")
    rst_p.add_argument("--timeout", type=float, default=5.0, help="Graceful stop timeout in seconds")
    rst_p.add_argument("--no-wait", action="store_false", dest="wait", default=True,
                       help="Return immediately without waiting for replacement readiness")
    rst_p.add_argument("--wait-timeout", type=float, default=None,
                       help="Bounded seconds to wait for replacement process readiness (default: 15s)")
    add_json_flag(rst_p, "Output restart result as JSON")
    rst_p.set_defaults(func=cmd_restart)

    reap_p = subparsers.add_parser("reap", help="Reap verified orphaned processes and reconcile stale registries")
    reap_p.add_argument("--apply", action="store_true", help="Apply reaping and reconciliation (default: dry-run)")
    add_json_flag(reap_p, "Output reap result as JSON")
    reap_p.set_defaults(func=cmd_reap)
