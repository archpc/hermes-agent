"""Model-facing coordination tools (G2 + minimal G4): resource claims and integration serialization.

Backed by hermes_cli/coordination.py (one SQLite file, CAS claims).
These tools are cooperative Hermes-side coordination, not OS confinement: they
govern Hermes tool boundaries and explicit integration releases, nothing else.
"""
from __future__ import annotations

import json
import logging
import os

from tools.registry import registry

logger = logging.getLogger(__name__)


def _gate() -> bool:
    try:
        from hermes_cli import coordination
        return coordination.enabled()
    except Exception:
        return False


def _owner(kw: dict) -> str:
    from hermes_cli.coordination import session_identity
    return session_identity(kw.get("session_id"))


def _parse_resource(resource: str) -> tuple[str, str]:
    """'repo:<path>#integrate:<branch>' -> integration key; 'wt:<path>' -> worktree
    key (so auto-claimed worktrees are releasable); anything else -> path key."""
    from hermes_cli import coordination
    text = (resource or "").strip()
    if text.startswith("repo:") and "#integrate:" in text:
        repo, branch = text[5:].split("#integrate:", 1)
        return coordination.integration_key(os.path.expanduser(repo), branch), "integration"
    if text.startswith("wt:"):
        return coordination.worktree_key(os.path.expanduser(text[3:])), "worktree"
    return coordination.path_key(os.path.expanduser(text)), "path"


def _coord_claim(args: dict, **kw) -> str:
    from hermes_cli import coordination
    resource = str(args.get("resource") or "").strip()
    if not resource:
        return json.dumps({"ok": False, "error": "resource is required (a path, or repo:<path>#integrate:<branch>)"})
    try:
        key, kind = _parse_resource(resource)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    owner = _owner(kw)
    raw_base_sha = args.get("base_sha")
    base_sha = str(raw_base_sha).strip() if raw_base_sha is not None else None
    note = str(args.get("note") or "")
    res = coordination.claim(
        key,
        kind,
        owner,
        meta={"note": note} if note else {},
        base_sha=base_sha if kind == "integration" else None,
    )
    res["resource_key"] = key
    return json.dumps(res, ensure_ascii=False)


def _coord_release(args: dict, **kw) -> str:
    from hermes_cli import coordination
    resource = str(args.get("resource") or "").strip()
    if not resource:
        return json.dumps({"ok": False, "error": "resource is required"})
    try:
        key, _kind = _parse_resource(resource)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    outcome = str(args.get("outcome") or "released").strip() or "released"
    evidence = args.get("evidence")
    if evidence is not None and not isinstance(evidence, dict):
        return json.dumps({"ok": False, "error": "evidence must be an object"})
    res = coordination.release(key, _owner(kw), outcome=outcome, evidence=evidence)
    return json.dumps(res, ensure_ascii=False)


def _coord_heartbeat(args: dict, **kw) -> str:
    from hermes_cli import coordination
    owner = _owner(kw)
    resource = str(args.get("resource") or "").strip()
    if resource:
        try:
            key, _kind = _parse_resource(resource)
        except ValueError as exc:
            return json.dumps({"ok": False, "error": str(exc)})
        ok = coordination.heartbeat(key, owner)
        return json.dumps({
            "ok": ok,
            "resource_key": key,
            **({} if ok else {"error": "not an active claim you own"}),
        })
    n = coordination.heartbeat_owned_claims(owner)
    return json.dumps({"ok": True, "renewed": n})


def _coord_status(args: dict, **kw) -> str:
    from hermes_cli import coordination
    owner = _owner(kw)
    all_claims = coordination.active_claims()
    owned = [c for c in all_claims if c["owner_session"] == owner]
    return json.dumps({
        "ok": True,
        "session": owner,
        "claims": owned,
        "all_claims": all_claims,
    }, ensure_ascii=False)


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }


registry.register(
    name="coord_claim",
    toolset="coordination",
    schema=_schema(
        "coord_claim",
        "Atomically claim a writable path or integration target ('repo:<path>#integrate:<branch>'). "
        "Fail-closed on live conflict; dead/expired owners are reclaimed; same-owner re-claim renews. "
        "Linked worktrees auto-claim on first write. Optional base_sha on integration targets verifies "
        "the branch head matches before claiming (fail-closed on mismatch).",
        {
            "resource": {"type": "string", "description": "Path, wt:<path>, or repo:<path>#integrate:<branch>."},
            "note": {"type": "string", "description": "Intent note visible to other sessions."},
            "base_sha": {"type": "string", "description": "Expected branch head SHA (integration targets only)."},
        },
        ["resource"],
    ),
    handler=_coord_claim,
    check_fn=_gate,
    emoji="🔒",
)

registry.register(
    name="coord_release",
    toolset="coordination",
    schema=_schema(
        "coord_release",
        "Release a resource claim you own. Integration claims with outcome='merged' require "
        "evidence {gate_command, exit_code: 0} from actually running the gate (fail-closed).",
        {
            "resource": {"type": "string"},
            "outcome": {"type": "string", "description": "released (default) | merged | abandoned"},
            "evidence": {"type": "object", "description": "{gate_command, exit_code, ...}"},
        },
        ["resource"],
    ),
    handler=_coord_release,
    check_fn=_gate,
    emoji="🔓",
)

registry.register(
    name="coord_heartbeat",
    toolset="coordination",
    schema=_schema(
        "coord_heartbeat",
        "Renew active claims so they do not expire. Omit resource to renew all owned claims, "
        "or pass a path / wt:<path> / repo:<path>#integrate:<branch>.",
        {
            "resource": {"type": "string", "description": "Optional target resource to renew."},
        },
        [],
    ),
    handler=_coord_heartbeat,
    check_fn=_gate,
    emoji="💓",
)

registry.register(
    name="coord_status",
    toolset="coordination",
    schema=_schema(
        "coord_status",
        "Show active coordination claims owned by this session and all active claims. Read-only.",
        {},
        [],
    ),
    handler=_coord_status,
    check_fn=_gate,
    emoji="📋",
)
