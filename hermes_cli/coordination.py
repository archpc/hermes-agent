"""Cross-session coordination: G2 resource claims and minimal G4 integration serialization.

Persistent storage justification:
- Dedicated zero-daemon SQLite file (``$HERMES_HOME/coordination.db``, WAL +
  ``BEGIN IMMEDIATE`` compare-and-swap, ONLY 2 tables: ``claims`` and
  ``claim_events``).
- Why NOT ``state.db``: ``state.db`` is the 1.42 GB conversation store; sharing
  it would introduce WAL contention and schema-migration coupling between
  ephemeral coordination leases and durable chat transcripts.
- Why NOT ``kanban.db``: ``kanban.db`` is scoped to kanban boards/cards and is
  unused by ad-hoc CLI sessions and ``/goals``.
- Why NOT ``spawn-ledger.json`` / ``processes.json`` / ``active_sessions.json``:
  flat JSON files lack atomic per-resource CAS and an append-only audit trail.

No daemon: every operation is a short transaction in the calling session's own
process; stale ownership is recovered from pid+start-time fingerprints and TTL
expiry, never from a background sweeper.

Scope (honest boundaries):
- Claims are cooperative Hermes-side ownership. Enforcement lives at the
  file-write and terminal-cwd tool boundaries and at explicit integration
  releases. Arbitrary shell commands, direct SQLite writers, and processes
  outside Hermes are NOT confined; this is not OS isolation.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_CLAIM_TTL_SECONDS = 900.0
# A claim whose owner pid is alive but whose heartbeat is older than its TTL is
# treated as wedged and reclaimable (kanban #29747 pattern): expires_at already
# encodes heartbeat + TTL, so plain expiry is the wedge test.

_SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
    resource_key    TEXT PRIMARY KEY,
    kind            TEXT NOT NULL,
    owner_session   TEXT NOT NULL,
    owner_pid       INTEGER NOT NULL,
    owner_start     REAL NOT NULL,
    claim_lock      TEXT NOT NULL,
    acquired_at     REAL NOT NULL,
    heartbeat_at    REAL NOT NULL,
    expires_at      REAL NOT NULL,
    meta            TEXT NOT NULL DEFAULT '{}',
    released_at     REAL,
    release_outcome TEXT
);
CREATE TABLE IF NOT EXISTS claim_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    resource_key  TEXT NOT NULL,
    event         TEXT NOT NULL,
    actor_session TEXT,
    detail        TEXT,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claim_events_key ON claim_events(resource_key, id);
"""


# ── configuration ──────────────────────────────────────────────────────

def coordination_config() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        cfg = load_config_readonly() or {}
        section = cfg.get("coordination") or {}
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def enabled() -> bool:
    """Master gate (config coordination.enabled, default True). Fail-open on config
    errors: a broken config read must not wedge tool execution. Parses string
    falsey spellings explicitly so 'false'/'0'/'no' actually disable it."""
    try:
        raw = coordination_config().get("enabled", True)
        if isinstance(raw, str):
            return raw.strip().lower() not in ("0", "false", "off", "no", "")
        return bool(raw)
    except Exception:
        return True


def claim_ttl_seconds() -> float:
    try:
        raw = coordination_config().get("claim_ttl_seconds", DEFAULT_CLAIM_TTL_SECONDS)
        ttl = float(raw)
        return ttl if ttl > 0 else DEFAULT_CLAIM_TTL_SECONDS
    except Exception:
        return DEFAULT_CLAIM_TTL_SECONDS


# ── storage ────────────────────────────────────────────────────────────

def db_path(hermes_home: Optional[Path | str] = None) -> Path:
    if hermes_home is not None:
        return Path(hermes_home) / "coordination.db"
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home()) / "coordination.db"


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    target = Path(path) if path else db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    # The WAL transition needs a momentary exclusive lock and can raise
    # "database is locked" under concurrent first-use even with busy_timeout set
    # (the busy handler is not invoked for journal_mode changes). Retry until one
    # process completes the transition; afterwards journal_mode=WAL is a no-op.
    last_err: Optional[Exception] = None
    for attempt in range(50):
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(_SCHEMA)
            return conn
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                raise
            last_err = exc
            time.sleep(0.02 * (attempt + 1))
    raise last_err if last_err else sqlite3.OperationalError("coordination store init failed")


def _connect_ro(path: Optional[Path] = None) -> Optional[sqlite3.Connection]:
    """Read-only connection for the view path: never creates the DB, never runs
    DDL or journal-mode PRAGMA (finding: snapshot must not mutate). None when the
    store does not exist yet."""
    target = Path(path) if path else db_path()
    if not target.exists():
        return None
    conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


# ── identity / liveness ────────────────────────────────────────────────

def process_start_time(pid: int) -> Optional[float]:
    try:
        import psutil  # type: ignore
        return float(psutil.Process(pid).create_time())
    except Exception:
        return None


def own_identity() -> tuple[int, float]:
    pid = os.getpid()
    start = process_start_time(pid)
    return pid, (start if start is not None else 0.0)


def _owner_alive(pid: int, start: float) -> Optional[bool]:
    """True/False when provable, None when liveness cannot be established.
    A recycled pid (start-time mismatch) is dead. Unknown is NOT dead: claims
    with unverifiable owners survive until TTL expiry (fail closed)."""
    if not pid or pid <= 0:
        return False
    try:
        import psutil  # type: ignore
        proc = psutil.Process(pid)
        live_start = float(proc.create_time())
    except Exception:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return None
        except OSError:
            return False
        return None  # alive but start time unknown
    if start and abs(live_start - start) > 1.0:
        return False
    return True


def _claimer_lock() -> str:
    import socket
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"


def session_identity(session_id: Optional[str] = None) -> str:
    """Stable owner id for a calling surface. Falls back to a process-unique id
    when the surface has no durable session id."""
    sid = (session_id or "").strip()
    return sid or f"pid:{os.getpid()}"


# ── resource keys ──────────────────────────────────────────────────────

def _validate_branch_name(branch: str) -> str:
    """Reject empty, option-like, or whitespace-bearing git branch names (argv option injection)."""
    b = (branch or "").strip()
    if not b or b.startswith("-") or any(ch.isspace() for ch in b):
        raise ValueError(f"invalid git branch name: {branch!r}")
    return b


def worktree_key(root: str) -> str:
    return "wt:" + os.path.realpath(root)


def path_key(path: str) -> str:
    return "path:" + os.path.realpath(path)


def integration_key(repo_root: str, branch: str) -> str:
    valid_branch = _validate_branch_name(branch)
    return "int:" + os.path.realpath(repo_root) + ":" + valid_branch


def parse_integration_key(key: str) -> Optional[tuple[str, str]]:
    if not key.startswith("int:"):
        return None
    rest = key[4:]
    repo, sep, branch = rest.rpartition(":")
    if not sep or not repo or not branch:
        return None
    try:
        branch = _validate_branch_name(branch)
    except ValueError:
        return None
    return repo, branch


def _verify_integration_base_sha(resource_key: str, base_sha: str) -> Optional[str]:
    """Verify git rev-parse <branch> matches base_sha. Fail-closed on mismatch,
    invalid branch name, or git error."""
    parsed = parse_integration_key(resource_key)
    if parsed is None:
        return f"invalid integration key: {resource_key}"
    repo, branch = parsed
    expected = (base_sha or "").strip()
    if not expected:
        return "base_sha must be a non-empty git SHA"
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--verify", branch],
            cwd=repo,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except Exception as exc:
        return f"git rev-parse failed for {branch} in {repo}: {exc}"
    if head.returncode != 0:
        detail = (head.stderr or head.stdout or "").strip()
        return f"git rev-parse failed for {branch} in {repo}: {detail or f'exit {head.returncode}'}"
    current = head.stdout.strip()
    if not current:
        return f"git rev-parse returned empty SHA for {branch} in {repo}"
    if current != expected:
        return (
            f"stale base_sha for {resource_key}: expected {expected}, "
            f"current {branch} head is {current}. Rebase and re-verify before claiming."
        )
    return None


# ── claims ─────────────────────────────────────────────────────────────

def _event(conn: sqlite3.Connection, key: str, event: str, actor: str,
           detail: Optional[dict] = None) -> None:
    conn.execute(
        "INSERT INTO claim_events (resource_key, event, actor_session, detail, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (key, event, actor, json.dumps(detail or {}, ensure_ascii=False), time.time()))


def _row_live(row: sqlite3.Row, now: float) -> tuple[bool, str]:
    """(conflicts, reason) for an unreleased claim row."""
    alive = _owner_alive(int(row["owner_pid"]), float(row["owner_start"]))
    if alive is False:
        return False, "owner-dead"
    if now >= float(row["expires_at"]):
        return False, "expired"
    return True, ("owner-live" if alive else "owner-unverified")


def claim(resource_key: str, kind: str, owner_session: str, *,
          meta: Optional[dict] = None, ttl_seconds: Optional[float] = None,
          base_sha: Optional[str] = None,
          conn: Optional[sqlite3.Connection] = None) -> dict[str, Any]:
    """Atomically claim a resource. Same-owner re-claim renews (idempotent).
    For integration resources, optional ``base_sha`` is verified against
    ``git rev-parse --verify <branch>`` (fail-closed on mismatch or git error).
    Returns {ok, renewed?, claim_lock?, conflict?: {owner_session, reason, ...}}."""
    if not resource_key or not owner_session:
        return {"ok": False, "error": "resource_key and owner_session are required"}
    if kind == "integration":
        if parse_integration_key(resource_key) is None:
            return {"ok": False, "error": f"invalid integration key: {resource_key}"}
        if base_sha is not None:
            if err := _verify_integration_base_sha(resource_key, base_sha):
                return {"ok": False, "error": err}
    meta_dict = dict(meta or {})
    if kind == "integration" and base_sha is not None:
        meta_dict["base_sha"] = base_sha.strip()
    ttl = float(ttl_seconds) if ttl_seconds and ttl_seconds > 0 else claim_ttl_seconds()
    pid, start = own_identity()
    now = time.time()
    own_conn = conn is None
    c = conn or _connect()
    try:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT * FROM claims WHERE resource_key = ?", (resource_key,)).fetchone()
        if row is not None and row["released_at"] is None:
            if row["owner_session"] == owner_session:
                lock = row["claim_lock"]
                merged_meta = meta_dict or json.loads(row["meta"] or "{}")
                c.execute(
                    "UPDATE claims SET heartbeat_at=?, expires_at=?, meta=?, owner_pid=?, owner_start=? "
                    "WHERE resource_key=? AND released_at IS NULL AND owner_session=?",
                    (now, now + ttl, json.dumps(merged_meta, ensure_ascii=False),
                     pid, start, resource_key, owner_session))
                _event(c, resource_key, "renewed", owner_session)
                c.commit()
                return {"ok": True, "renewed": True, "claim_lock": lock,
                        "expires_at": now + ttl}
            conflicts, reason = _row_live(row, now)
            if conflicts:
                c.rollback()
                return {"ok": False, "conflict": {
                    "resource_key": resource_key,
                    "owner_session": row["owner_session"],
                    "owner_pid": int(row["owner_pid"]),
                    "kind": row["kind"],
                    "acquired_at": float(row["acquired_at"]),
                    "expires_at": float(row["expires_at"]),
                    "reason": reason,
                }}
            prior = {"owner_session": row["owner_session"], "reason": reason}
        else:
            prior = None
        lock = _claimer_lock()
        c.execute(
            "INSERT INTO claims (resource_key, kind, owner_session, owner_pid, owner_start, "
            "claim_lock, acquired_at, heartbeat_at, expires_at, meta, released_at, release_outcome) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL) "
            "ON CONFLICT(resource_key) DO UPDATE SET kind=excluded.kind, "
            "owner_session=excluded.owner_session, owner_pid=excluded.owner_pid, "
            "owner_start=excluded.owner_start, claim_lock=excluded.claim_lock, "
            "acquired_at=excluded.acquired_at, heartbeat_at=excluded.heartbeat_at, "
            "expires_at=excluded.expires_at, meta=excluded.meta, "
            "released_at=NULL, release_outcome=NULL",
            (resource_key, kind, owner_session, pid, start, lock, now, now, now + ttl,
             json.dumps(meta_dict, ensure_ascii=False)))
        _event(c, resource_key, "reclaimed" if prior else "claimed", owner_session, prior)
        c.commit()
        return {"ok": True, "renewed": False, "claim_lock": lock, "expires_at": now + ttl,
                **({"reclaimed_from": prior} if prior else {})}
    except Exception:
        try:
            c.rollback()
        except Exception:
            pass
        raise
    finally:
        if own_conn:
            c.close()


def heartbeat(resource_key: str, owner_session: str, *,
              ttl_seconds: Optional[float] = None,
              conn: Optional[sqlite3.Connection] = None) -> bool:
    """Extend a claim we own. False when we don't own it (or it is gone)."""
    ttl = float(ttl_seconds) if ttl_seconds and ttl_seconds > 0 else claim_ttl_seconds()
    now = time.time()
    own_conn = conn is None
    c = conn or _connect()
    try:
        c.execute("BEGIN IMMEDIATE")
        cur = c.execute(
            "UPDATE claims SET heartbeat_at=?, expires_at=? "
            "WHERE resource_key=? AND released_at IS NULL AND owner_session=?",
            (now, now + ttl, resource_key, owner_session))
        c.commit()
        return cur.rowcount > 0
    finally:
        if own_conn:
            c.close()


def heartbeat_owned_claims(owner_session: str, *, ttl_seconds: Optional[float] = None) -> int:
    """Renew EVERY active claim this session owns (path, worktree, integration).

    Explicit claims (path/integration) are not renewed by the write-boundary
    auto-heartbeat, so without this a live owner loses them at TTL (finding:
    unreachable heartbeat). Called at turn checkpoints and via coord_heartbeat.
    Returns the number of claims renewed."""
    ttl = float(ttl_seconds) if ttl_seconds and ttl_seconds > 0 else claim_ttl_seconds()
    now = time.time()
    c = _connect()
    try:
        c.execute("BEGIN IMMEDIATE")
        cur = c.execute(
            "UPDATE claims SET heartbeat_at=?, expires_at=? "
            "WHERE released_at IS NULL AND owner_session=?",
            (now, now + ttl, owner_session))
        c.commit()
        return cur.rowcount
    finally:
        c.close()


def release_owned_claims(owner_session: str, *, outcome: str = "session-closed") -> int:
    """Release every active claim a session owns (session-end cleanup). Integration
    claims are released WITHOUT a merged outcome (no evidence implied). Returns count."""
    now = time.time()
    c = _connect()
    try:
        c.execute("BEGIN IMMEDIATE")
        cur = c.execute(
            "UPDATE claims SET released_at=?, release_outcome=? "
            "WHERE released_at IS NULL AND owner_session=? AND kind != 'integration'",
            (now, outcome, owner_session))
        # Integration claims need explicit evidence-gated release; mark them abandoned
        # on session close so they do not linger, but never claim 'merged'.
        cur2 = c.execute(
            "UPDATE claims SET released_at=?, release_outcome='abandoned' "
            "WHERE released_at IS NULL AND owner_session=? AND kind = 'integration'",
            (now, owner_session))
        c.commit()
        return cur.rowcount + cur2.rowcount
    finally:
        c.close()


def prune_dead_claims() -> int:
    """Delete claim rows whose owner is provably dead AND past TTL, plus released
    rows older than a retention window. Bounds table growth and the per-write scan
    cost (finding: unbounded growth). Returns rows deleted."""
    now = time.time()
    retention = 7 * 86400.0
    c = _connect()
    try:
        c.execute("BEGIN IMMEDIATE")
        rows = c.execute(
            "SELECT resource_key, owner_pid, owner_start, expires_at FROM claims "
            "WHERE released_at IS NULL").fetchall()
        dead_keys = []
        for r in rows:
            if now >= float(r["expires_at"]) and _owner_alive(int(r["owner_pid"]), float(r["owner_start"])) is False:
                dead_keys.append(r["resource_key"])
        n = 0
        for key in dead_keys:
            n += c.execute("DELETE FROM claims WHERE resource_key=? AND released_at IS NULL", (key,)).rowcount
        n += c.execute("DELETE FROM claims WHERE released_at IS NOT NULL AND released_at < ?",
                       (now - retention,)).rowcount
        c.commit()
        return n
    finally:
        c.close()


def release(resource_key: str, owner_session: str, *, outcome: str = "released",
            evidence: Optional[dict] = None,
            conn: Optional[sqlite3.Connection] = None) -> dict[str, Any]:
    """Release a claim we own (CAS on owner). Integration claims released with
    outcome='merged' require gate evidence: a gate command that exited 0."""
    now = time.time()
    own_conn = conn is None
    c = conn or _connect()
    try:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute("SELECT * FROM claims WHERE resource_key=? AND released_at IS NULL",
                        (resource_key,)).fetchone()
        if row is None:
            c.rollback()
            return {"ok": False, "error": "no active claim", "resource_key": resource_key}
        if row["owner_session"] != owner_session:
            c.rollback()
            return {"ok": False, "error": "not the owner",
                    "owner_session": row["owner_session"], "resource_key": resource_key}
        if row["kind"] == "integration" and outcome == "merged":
            err = _validate_merge_evidence(evidence)
            if err:
                c.rollback()
                return {"ok": False, "error": err, "resource_key": resource_key}
        meta = json.loads(row["meta"] or "{}")
        if evidence:
            meta["evidence"] = evidence
        c.execute(
            "UPDATE claims SET released_at=?, release_outcome=?, meta=? "
            "WHERE resource_key=? AND released_at IS NULL AND owner_session=?",
            (now, outcome, json.dumps(meta, ensure_ascii=False), resource_key, owner_session))
        _event(c, resource_key, "released", owner_session,
               {"outcome": outcome, "evidence": evidence or {}})
        c.commit()
        return {"ok": True, "resource_key": resource_key, "outcome": outcome}
    except Exception:
        try:
            c.rollback()
        except Exception:
            pass
        raise
    finally:
        if own_conn:
            c.close()


def _validate_merge_evidence(evidence: Optional[dict]) -> Optional[str]:
    """Fail closed: a merged integration must carry a passing gate receipt."""
    if not isinstance(evidence, dict):
        return ("integration release with outcome='merged' requires evidence: "
                "{gate_command, exit_code: 0, ...}")
    gate = str(evidence.get("gate_command") or "").strip()
    if not gate:
        return "evidence.gate_command is required (the verification command that ran)"
    raw_exit = evidence.get("exit_code")
    if raw_exit is None or isinstance(raw_exit, bool):
        return "evidence.exit_code is required and must be an integer"
    try:
        exit_code = int(raw_exit)
    except (TypeError, ValueError):
        return "evidence.exit_code is required and must be an integer"
    if exit_code != 0:
        return f"evidence.exit_code must be 0 for outcome='merged' (got {exit_code})"
    return None


def active_claims(conn: Optional[sqlite3.Connection] = None) -> list[dict[str, Any]]:
    own_conn = conn is None
    c = conn or _connect()
    try:
        rows = c.execute(
            "SELECT * FROM claims WHERE released_at IS NULL ORDER BY acquired_at").fetchall()
        now = time.time()
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = json.loads(d.get("meta") or "{}")
            conflicts, reason = _row_live(r, now)
            d["live"] = conflicts
            d["liveness"] = reason
            out.append(d)
        return out
    finally:
        if own_conn:
            c.close()


def active_claims_ro(hermes_home: Optional[Path | str] = None) -> list[dict[str, Any]]:
    """Read-only active claims view: never creates coordination.db or runs DDL.
    Returns [] when the database file does not exist yet."""
    target = db_path(hermes_home)
    c = _connect_ro(target)
    if c is None:
        return []
    try:
        return active_claims(conn=c)
    finally:
        c.close()


def get_claim(resource_key: str, conn: Optional[sqlite3.Connection] = None) -> Optional[dict]:
    own_conn = conn is None
    c = conn or _connect()
    try:
        r = c.execute("SELECT * FROM claims WHERE resource_key=? AND released_at IS NULL",
                      (resource_key,)).fetchone()
        if r is None:
            return None
        d = dict(r)
        d["meta"] = json.loads(d.get("meta") or "{}")
        return d
    finally:
        if own_conn:
            c.close()


# ── enforcement helpers (tool boundaries) ──────────────────────────────

_WT_CACHE: dict[str, tuple[Optional[str], float]] = {}
_WT_CACHE_TTL = 60.0
_WT_CACHE_MAX = 4096


def _worktree_root(path: str) -> Optional[str]:
    """The linked git worktree root containing *path*, or None. Canonical
    checkouts (git-dir == common-dir) return None: they are shared by design and
    are only governed by explicit claims, never auto-claimed.

    Results are cached per directory for 60s: write-boundary checks run on every
    file write and three git spawns per write would be a real tax. A worktree's
    identity does not change while it exists; a new worktree at a cached path is
    picked up when the entry expires."""
    try:
        candidate = path if os.path.isdir(path) else os.path.dirname(path)
        # Walk up to the nearest EXISTING ancestor: write_file creates directories
        # as needed, so a first write into a fresh nested subdir must still resolve
        # its worktree root (finding: non-existent-parent bypass).
        while candidate and not os.path.isdir(candidate):
            parent = os.path.dirname(candidate)
            if parent == candidate:
                break
            candidate = parent
        if not candidate or not os.path.isdir(candidate):
            return None
        now = time.time()
        hit = _WT_CACHE.get(candidate)
        if hit is not None and now - hit[1] < _WT_CACHE_TTL:
            return hit[0]
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=candidate,
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
                             stdin=subprocess.DEVNULL, check=False)
        root: Optional[str] = None
        if top.returncode == 0:
            cand_root = os.path.realpath(top.stdout.strip())
            gitdir = subprocess.run(["git", "rev-parse", "--absolute-git-dir"], cwd=cand_root,
                                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
                                    stdin=subprocess.DEVNULL, check=False)
            common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                    cwd=cand_root, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
                                    stdin=subprocess.DEVNULL, check=False)
            if (gitdir.returncode == 0 and common.returncode == 0
                    and os.path.realpath(gitdir.stdout.strip()) != os.path.realpath(common.stdout.strip())):
                root = cand_root
        if len(_WT_CACHE) >= _WT_CACHE_MAX:
            _WT_CACHE.clear()
        _WT_CACHE[candidate] = (root, now)
        return root
    except Exception:
        return None


def check_write_boundary(path: str, session_id: Optional[str], *,
                         auto_claim_worktrees: bool = True) -> Optional[str]:
    """Refusal reason when *path* is owned by another live session, else None.

    Order: explicit path claims covering the target, then the linked-worktree
    owner. An unclaimed linked worktree is auto-claimed by the first writer
    (one writable worktree per writer). Unknown/unprovable states fail OPEN for
    access (no claim known) but claims themselves fail CLOSED on conflict.
    """
    if not enabled():
        return None
    # Delegated children (delegate_task / kanban workers) act under their parent's
    # workspace authority and share its claim; enforcing a distinct per-child owner
    # would make parent and children race for one worktree (finding: delegation
    # regression). Children inherit the parent's ownership instead.
    try:
        from agent.delegation_context import is_delegated_child_process_context
        if is_delegated_child_process_context():
            return None
    except Exception:
        pass
    owner = session_identity(session_id)
    try:
        target = os.path.realpath(path)
    except Exception:
        return None
    try:
        claims = active_claims()
    except Exception:
        logger.debug("coordination: claim read failed; allowing write", exc_info=True)
        return None
    now = time.time()
    covering: list[dict] = []
    for cl in claims:
        if cl["kind"] == "path" and cl["resource_key"].startswith("path:"):
            base = cl["resource_key"][5:]
            if target == base or target.startswith(base + os.sep):
                covering.append(cl)
    wt_root = _worktree_root(target)
    if wt_root:
        wt_cl = next((cl for cl in claims
                      if cl["kind"] == "worktree" and cl["resource_key"] == worktree_key(wt_root)), None)
        if wt_cl:
            covering.append(wt_cl)
    for cl in covering:
        if cl["owner_session"] == owner:
            if now - float(cl["heartbeat_at"]) > claim_ttl_seconds() / 4:
                try:
                    heartbeat(cl["resource_key"], owner)
                except Exception:
                    pass
            continue
        if not cl["live"]:
            continue  # dead/expired: reclaimable below, not a conflict
        return (f"resource owned by another live session: {cl['resource_key']} "
                f"(owner {cl['owner_session']}, pid {cl['owner_pid']}, "
                f"expires {cl['expires_at']:.0f}). Wait for release or work in your "
                f"own worktree. Not os-level confinement: this refusal is Hermes "
                f"tool-boundary enforcement.")
    if auto_claim_worktrees and wt_root:
        try:
            res = claim(worktree_key(wt_root), "worktree", owner,
                        meta={"auto": True, "first_writer": True})
            if not res.get("ok") and res.get("conflict"):
                other = res["conflict"]
                return (f"worktree {wt_root} was just claimed by {other['owner_session']} "
                        f"(pid {other['owner_pid']}). Work in your own worktree.")
        except Exception:
            logger.debug("coordination: auto-claim failed; allowing write", exc_info=True)
    return None


def check_cwd_boundary(cwd: str, session_id: Optional[str]) -> Optional[str]:
    """Terminal working-directory gate: same ownership rules as writes."""
    if not enabled() or not cwd:
        return None
    return check_write_boundary(cwd, session_id, auto_claim_worktrees=False)
