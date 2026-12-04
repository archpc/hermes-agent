"""Read-only session observability collector for ``/stats`` and ``/tokens``.

This module is the single read path between persistent session facts (``state.db``) and the
live in-memory telemetry recorder attached to an ``AIAgent`` (``agent._session_telemetry``,
see :mod:`agent.session_telemetry`).  It is intentionally:

* **read-only** — SQLite is opened through a ``file:...?mode=ro`` URI with
  ``PRAGMA query_only = ON``; the database file is never created or migrated and no write
  lock is ever requested;
* **schema tolerant** — tables/columns are discovered through ``sqlite_master`` and
  ``PRAGMA table_info`` so legacy ``state.db`` files (no ``session_model_usage``, no
  ``reasoning_tokens``/``cache_*_tokens``, no ``async_delegations``) read cleanly;
* **side-effect free** — no LLM/network calls, no ``last_activity`` updates, no session
  mutation, no telemetry snapshot mutation;
* **honest** — unknown costs stay ``None`` (never a fabricated ``$0.00``) and historical
  DB-only sessions report ``None`` for timing fields that were never measured.

Accounting lineage
------------------
Usage is partitioned exactly like
``persistence/sqlite/conversation/_store/usage.py::session_usage_receipt``:

``direct``
    ``task == ''`` rows on the session's own compression lineage (after the nearest
    ``_branched_from`` / ``_reset_from`` / ``_delegate_from`` usage boundary).
``auxiliary``
    ``task != ''`` rows on that same lineage (vision, compression, title generation, ...).
``delegated``
    rows on delegated child/descendant sessions, walking ``parent_session_id`` and
    ``model_config._delegate_from`` while *excluding* branch/reset boundaries and folding
    each child's compression continuations in.

``inclusive`` is ``sum_token_buckets([direct, auxiliary, delegated])``; the three buckets
are disjoint by construction, so nothing is double counted.

Token semantics follow ``agent/usage_pricing.py::CanonicalUsage``:
stored ``input_tokens`` is *uncached* input, total prompt tokens add cache read + cache
write, and ``reasoning_tokens`` is a detail field that is **not** added a second time on
top of ``output_tokens``.

Live/DB reconciliation
----------------------
``state.db`` is authoritative for everything already flushed.  Token deltas still sitting
in the agent store's queue (``store._token_queue``) are read (not drained, not flushed)
and added.  When the store exposes that queue, the reconciled bucket is
``max(persisted + pending, live_telemetry)`` per token field — the ``max`` only absorbs a
completed request whose delta has not been enqueued yet.  When there is no live store at
all (a pure historical read, or an in-memory test double) the DB cannot contain this
process's calls, so the live telemetry tail is added to the persisted history.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sqlite3
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any
from urllib.parse import quote

from hermes_cli.stats_contract import (
    DEFAULT_STALL_THRESHOLD_S,
    STATS_SCHEMA_VERSION,
    aggregate_duration,
    build_token_bucket,
    compute_distribution,
    concurrency_factor,
    peak_concurrency,
    sum_token_buckets,
    union_duration,
    utc_iso,
)

__all__ = ["collect_session_stats"]

#: ``sessions.end_reason`` values that denote a reset / new-conversation boundary in
#: pre-marker databases (kept identical to ``persistence.sqlite._schema_ddl._RESET_END_REASONS``).
_RESET_END_REASONS = frozenset(
    ("session_reset", "session_switch", "idle", "daily", "suspended", "resume_pending_expired")
)

_ROLE_ORDER = {"direct": 0, "auxiliary": 1, "delegated": 2}

# Billing-route provider aliases -> canonical provider family.  Only aliases that name the
# same billing entity are folded; a relay/custom route keeps its own provider id.
_PROVIDER_ALIASES = {
    "openai-codex": "openai",
    "openai_codex": "openai",
    "codex": "openai",
    "chatgpt": "openai",
    "openai-chatgpt": "openai",
    "anthropic-oauth": "anthropic",
    "claude": "anthropic",
    "claude-code": "anthropic",
    "google-gemini": "google",
    "gemini": "google",
    "nousresearch": "nous",
    "nous-research": "nous",
    "nous_research": "nous",
    "deepseek-api": "deepseek",
    "xai-oauth": "xai",
    "grok": "xai",
    "kimi-code": "kimi",
}

_BILLING_MODE_ALIASES = {
    "subscription_included": "subscription",
    "subscription-included": "subscription",
    "included": "subscription",
    "subscription": "subscription",
    "api": "pay_per_token",
    "pay-per-token": "pay_per_token",
    "pay_per_token": "pay_per_token",
    "usage": "pay_per_token",
    "": "unknown",
    "none": "unknown",
}

_INCLUDED_STATUSES = frozenset(("included", "subscription", "subscription_included"))
_ACTUAL_STATUSES = frozenset(("actual", "final", "billed"))


# ---------------------------------------------------------------------------
# scalar helpers
# ---------------------------------------------------------------------------


def _finite(value: Any) -> float | None:
    """Return *value* as a finite float, or ``None`` for missing/NaN/inf/bool."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _non_negative(value: Any) -> float | None:
    num = _finite(value)
    if num is None or num < 0:
        return None
    return num


def _int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: Any) -> int:
    num = _int_or_none(value)
    return num if num is not None and num > 0 else 0


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8", "replace")
        except Exception:
            return None
    text = str(value).strip()
    return text or None


def _sanitize(value: Any, *, max_chars: int = 500) -> str | None:
    """Force-redact one error/message/reason string (defence in depth).

    ``/stats json`` serializes the collected payload verbatim, so every free-text field the
    payload carries must already be masked here -- independent of ``HERMES_REDACT_SECRETS``
    and of whether the caller fed us a raw snapshot dict or a recorder snapshot.
    """
    text = _text(value)
    if text is None:
        return None
    try:
        from agent.session_telemetry import sanitize_telemetry_text

        cleaned = sanitize_telemetry_text(text, max_chars=max_chars)
    except Exception:
        cleaned = None
    return cleaned if cleaned is not None else text


def _parse_json_object(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, (str, bytes)):
        return {}
    try:
        loaded = json.loads(raw)
    except (TypeError, ValueError, UnicodeDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def normalize_provider(provider: Any) -> str | None:
    """Canonical provider family for reporting (``openai-codex`` -> ``openai``)."""
    text = _text(provider)
    if text is None:
        return None
    key = text.lower().replace(" ", "_")
    return _PROVIDER_ALIASES.get(key, text.lower())


def normalize_model(model: Any) -> str | None:
    """Strip a leading provider namespace (``openai/gpt-5`` -> ``gpt-5``)."""
    text = _text(model)
    if text is None:
        return None
    if "/" in text:
        head, tail = text.split("/", 1)
        known = set(_PROVIDER_ALIASES) | {"openai", "anthropic", "google", "deepseek", "nous", "xai", "kimi", "openrouter"}
        if head and tail and head.lower() in known:
            return tail
    return text


def normalize_billing_mode(mode: Any) -> str:
    text = (_text(mode) or "").lower().replace(" ", "_")
    return _BILLING_MODE_ALIASES.get(text, text or "unknown")


def _json_safe(value: Any) -> Any:
    """Recursively coerce to JSON-safe primitives (NaN/Inf -> None, tuples -> lists)."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (datetime,)):
        try:
            return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
        except Exception:
            return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    return num if math.isfinite(num) else None


# ---------------------------------------------------------------------------
# read-only sqlite view
# ---------------------------------------------------------------------------


class _Db:
    """Schema-introspecting, strictly read-only view over a ``state.db`` file."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.row_factory = sqlite3.Row
        self._columns: dict[str, set[str]] = {}
        self._tables: set[str] = set()
        try:
            for row in self.conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"):
                name = row[0]
                if not isinstance(name, str):
                    continue
                self._tables.add(name)
                self._columns[name] = {
                    str(info[1]) for info in self.conn.execute(f'PRAGMA table_info("{_quote_ident(name)}")')
                }
        except sqlite3.DatabaseError:
            self._tables = set()
            self._columns = {}

    def has_table(self, name: str) -> bool:
        return name in self._tables

    def columns(self, table: str) -> set[str]:
        return self._columns.get(table, set())

    def has_column(self, table: str, column: str) -> bool:
        return column in self.columns(table)

    def rows(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        try:
            cursor = self.conn.execute(sql, tuple(params))
        except sqlite3.DatabaseError:
            return []
        try:
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.DatabaseError:
            return []
        finally:
            cursor.close()

    def one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        rows = self.rows(sql, params)
        return rows[0] if rows else None

    # -- typed helpers ------------------------------------------------------
    def session(self, session_id: str | None) -> dict[str, Any] | None:
        if not session_id or not self.has_table("sessions"):
            return None
        return self.one("SELECT * FROM sessions WHERE id = ?", (session_id,))

    def session_columns(self) -> set[str]:
        return self.columns("sessions")

    def number(self, row: Mapping[str, Any] | None, column: str) -> float | None:
        return _finite(row.get(column)) if row else None


def _quote_ident(name: str) -> str:
    return name.replace('"', '""')


def _open_readonly(path: Path) -> sqlite3.Connection | None:
    """Open *path* read-only; return ``None`` when it is absent or unreadable."""
    try:
        if not path.is_file():
            return None
    except OSError:
        return None
    uri = f"file:{quote(str(path), safe='/')}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    except sqlite3.Error:
        # A WAL database whose -shm file is unavailable can still be read immutably; that
        # snapshot may miss un-checkpointed WAL frames but remains strictly read-only.
        try:
            conn = sqlite3.connect(f"file:{quote(str(path), safe='/')}?mode=ro&immutable=1", uri=True, timeout=2.0)
        except sqlite3.Error:
            return None
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 2000")
        # Touch the schema so corruption is detected here, not mid-report.
        conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
    except sqlite3.DatabaseError:
        conn.close()
        return None
    return conn


def _store_db_path(store: Any) -> Any | None:
    """Best-effort ``db_path`` of *store* without tripping refusal ``__getattr__`` shims.

    ``GatewaySessionStore.__getattr__`` returns a callable that raises
    ``GatewayClientError`` for any unknown attribute (including ``db_path``), so a plain
    ``getattr`` both invokes a non-path object and can abort resolution entirely.  Read the
    instance ``__dict__``/class statically instead and only accept a real path value.
    """
    if store is None:
        return None
    candidate: Any = None
    try:
        data = vars(store)
    except TypeError:
        data = None
    if isinstance(data, dict):
        candidate = data.get("db_path")
    if candidate is None:
        try:
            candidate = inspect.getattr_static(store, "db_path", None)
        except Exception:
            candidate = None
    if candidate is None:
        return None
    if callable(candidate):
        try:
            candidate = candidate()
        except Exception:
            return None
    if candidate is None or callable(candidate):
        return None
    if isinstance(candidate, (str, bytes, os.PathLike)):
        return candidate
    return None


def _resolve_db_path(
    db_path: str | Path | None, session_db: Any, agent: Any
) -> Path | None:
    """Resolve the ``state.db`` path, falling through every candidate on failure.

    An explicit *db_path* always wins (even when the file is absent: the caller may report a
    graceful empty payload).  Otherwise each store is inspected for a genuine path value; a
    store that only offers a refusal wrapper (``GatewaySessionStore``) is skipped and
    resolution proceeds to the agent store and finally ``$HERMES_HOME/state.db``.
    """
    if db_path is not None:
        try:
            return Path(db_path).expanduser()
        except (TypeError, ValueError):
            return None
    for store in (session_db, getattr(agent, "_session_db", None) if agent is not None else None):
        candidate = _store_db_path(store)
        if candidate is not None:
            try:
                return Path(candidate).expanduser()
            except (TypeError, ValueError):
                continue
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()) / "state.db"
    except Exception:
        return Path.home() / ".hermes" / "state.db"


# ---------------------------------------------------------------------------
# lineage
# ---------------------------------------------------------------------------


def _session_key(row: Mapping[str, Any] | None) -> str:
    return str((row or {}).get("session_key") or "")


def _model_config(row: Mapping[str, Any] | None) -> dict[str, Any]:
    return _parse_json_object((row or {}).get("model_config"))


def _is_reset_child(row: Mapping[str, Any], parent: Mapping[str, Any] | None) -> bool:
    if _model_config(row).get("_reset_from"):
        return True
    if not parent:
        return False
    if parent.get("end_reason") in _RESET_END_REASONS:
        child_key = _session_key(row)
        return bool(child_key) and child_key == _session_key(parent)
    return False


def _is_branch_child(row: Mapping[str, Any], parent: Mapping[str, Any] | None) -> bool:
    if _model_config(row).get("_branched_from"):
        return True
    if not parent or parent.get("end_reason") != "branched":
        return False
    child_started = _finite(row.get("started_at"))
    parent_ended = _finite(parent.get("ended_at"))
    return child_started is not None and parent_ended is not None and child_started >= parent_ended


def _is_compression_child(row: Mapping[str, Any], parent: Mapping[str, Any] | None) -> bool:
    if not parent or parent.get("end_reason") != "compression":
        return False
    return not (_is_branch_child(row, parent) or _is_reset_child(row, parent) or _model_config(row).get("_delegate_from"))


def _is_usage_boundary(row: Mapping[str, Any] | None, parent: Mapping[str, Any] | None = None) -> bool:
    config = _model_config(row)
    if config.get("_branched_from") or config.get("_reset_from") or config.get("_delegate_from"):
        return True
    if row is not None and parent is not None and _is_reset_child(row, parent):
        return True
    return False


def _root_to_tip(db: _Db, session_id: str) -> list[str]:
    """Parent walk (root-first) with a cycle/cap guard."""
    chain: list[str] = []
    current: str | None = session_id
    while current and current not in chain and len(chain) < 250:
        chain.append(current)
        row = db.session(current)
        parent = row.get("parent_session_id") if row else None
        current = str(parent) if parent else None
    chain.reverse()
    return chain or ([session_id] if session_id else [])


def _compression_child(db: _Db, parent_id: str) -> str | None:
    if not db.has_table("sessions") or not db.has_column("sessions", "parent_session_id"):
        return None
    parent = db.session(parent_id)
    if not parent or parent.get("end_reason") != "compression":
        return None
    candidates = db.rows("SELECT * FROM sessions WHERE parent_session_id = ?", (parent_id,))
    eligible: list[tuple[tuple[float, float, float], str]] = []
    for row in candidates:
        if not _is_compression_child(row, parent):
            continue
        if str(row.get("source") or "") == "tool":
            continue
        end_reason = str(row.get("end_reason") or "")
        rank = 0.0 if end_reason == "compression" else (1.0 if row.get("ended_at") is None else 2.0)
        last_active = _finite(row.get("last_activity_at"))
        if last_active is None:
            last_active = _finite(row.get("ended_at"))
        if last_active is None:
            last_active = _finite(row.get("started_at")) or 0.0
        started = _finite(row.get("started_at")) or 0.0
        eligible.append(((rank, -last_active, -started), str(row.get("id") or "")))
    if not eligible:
        return None
    eligible.sort()
    return eligible[0][1] or None


def _compression_chain(db: _Db, session_id: str) -> list[str]:
    chain = [session_id]
    seen = {session_id}
    current = session_id
    for _ in range(1000):
        child = _compression_child(db, current)
        if not child or child in seen:
            break
        seen.add(child)
        chain.append(child)
        current = child
    return chain


def _own_lineage(db: _Db, session_id: str) -> list[str]:
    """Root->tip compression lineage, truncated at the nearest usage boundary."""
    if not db.has_table("sessions"):
        return [session_id] if session_id else []
    tip = _compression_chain(db, session_id)[-1] if session_id else session_id
    chain = _root_to_tip(db, tip)
    for index in range(len(chain) - 1, -1, -1):
        row = db.session(chain[index])
        parent_id = row.get("parent_session_id") if row else None
        parent = db.session(str(parent_id)) if parent_id else None
        if _is_usage_boundary(row, parent):
            chain = chain[index:]
            break
    return list(dict.fromkeys(sid for sid in chain if sid))


def _delegate_children(db: _Db, frontier: Sequence[str]) -> list[str]:
    """Direct delegate children of *frontier* (marker or untagged subagent child)."""
    if not db.has_table("sessions"):
        return []
    frontier_set = {sid for sid in frontier if sid}
    if not frontier_set:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for start in range(0, len(frontier), 200):
        chunk = list(frontier_set)[start : start + 200]
        placeholders = ",".join("?" * len(chunk))
        sql = (
            "SELECT * FROM sessions WHERE parent_session_id IN ("
            + placeholders
            + ") OR json_extract(CASE WHEN json_valid(model_config) THEN model_config ELSE json_object() END, "
            "'$._delegate_from') IN (" + placeholders + ")"
        )
        for row in db.rows(sql, chunk + chunk):
            sid = str(row.get("id") or "")
            if not sid or sid in seen:
                continue
            config = _model_config(row)
            delegate_from = str(config.get("_delegate_from") or "")
            parent = db.session(str(row.get("parent_session_id") or "")) if row.get("parent_session_id") else None
            if delegate_from in frontier_set:
                seen.add(sid)
                found.append(sid)
                continue
            if not row.get("parent_session_id"):
                continue
            if _is_branch_child(row, parent) or _is_reset_child(row, parent) or _is_compression_child(row, parent):
                continue
            seen.add(sid)
            found.append(sid)
    return found


def _delegated_descendants(db: _Db, own_ids: Sequence[str]) -> list[str]:
    seen = {sid for sid in own_ids if sid}
    delegated: list[str] = []
    frontier = list(dict.fromkeys(sid for sid in own_ids if sid))
    for _ in range(50):
        if not frontier:
            break
        children = [sid for sid in _delegate_children(db, frontier) if sid not in seen]
        if not children:
            break
        expanded: list[str] = []
        for child in children:
            if child in seen:
                continue
            seen.add(child)
            expanded.append(child)
            for segment in _compression_chain(db, child)[1:]:
                if segment not in seen:
                    seen.add(segment)
                    expanded.append(segment)
        delegated.extend(expanded)
        frontier = expanded or children
    return delegated


def _user_message_timestamps(db: _Db, session_ids: Sequence[str]) -> list[float]:
    """Timestamps of user-role messages on the coordinator lineage (empty for legacy schemas)."""
    if not session_ids or not db.has_table("messages"):
        return []
    columns = db.columns("messages")
    if not {"session_id", "role", "timestamp"} <= columns:
        return []
    timestamps: list[float] = []
    for chunk in _chunks(list(session_ids)):
        placeholders = ",".join("?" * len(chunk))
        try:
            cursor = db.conn.execute(
                f"SELECT timestamp FROM messages WHERE session_id IN ({placeholders}) AND role = 'user' "
                "ORDER BY timestamp ASC",
                tuple(chunk),
            )
            for row in cursor.fetchall():
                value = _finite(row[0])
                if value is not None:
                    timestamps.append(value)
            cursor.close()
        except sqlite3.DatabaseError:
            return []
    timestamps.sort()
    return timestamps


def _historical_last_turn(
    db: _Db | None,
    session_ids: Sequence[str],
    session_row: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Reconstruct the final user->assistant turn from ``messages`` for DB-only sessions.

    Message rows know *when* a turn's prompt and answer were persisted, but nothing about
    model timing (no TTFC/TTFT/generation samples, no interval rings), so every unsupported
    timing field stays explicitly ``None`` instead of a fabricated zero.
    """
    if db is None or not session_ids or not db.has_table("messages"):
        return None
    columns = db.columns("messages")
    if not {"session_id", "role", "timestamp"} <= columns:
        return None
    order_by = "timestamp ASC, id ASC" if "id" in columns else "timestamp ASC"
    rows: list[dict[str, Any]] = []
    for chunk in _chunks(list(session_ids)):
        placeholders = ",".join("?" * len(chunk))
        try:
            rows.extend(
                db.rows(
                    f"SELECT role, timestamp FROM messages WHERE session_id IN ({placeholders}) "
                    f"ORDER BY {order_by}",
                    chunk,
                )
            )
        except sqlite3.DatabaseError:
            return None
    if not rows:
        return None
    assistant_index = next(
        (
            index
            for index in range(len(rows) - 1, -1, -1)
            if str(rows[index].get("role") or "").lower() == "assistant"
        ),
        None,
    )
    if assistant_index is None:
        return None
    user_index = next(
        (
            index
            for index in range(assistant_index, -1, -1)
            if str(rows[index].get("role") or "").lower() == "user"
        ),
        None,
    )
    ended = _finite(rows[assistant_index].get("timestamp"))
    started = _finite(rows[user_index].get("timestamp")) if user_index is not None else None
    if started is not None and ended is not None and ended < started:
        started = None
    end_reason = str((session_row or {}).get("end_reason") or "").strip().lower()
    # ``compression`` says the lineage segment was compressed, not that the last turn failed;
    # never surface it as a turn exit reason.
    lineage_only = end_reason == "compression"
    status = {
        "completed": "completed",
        "interrupted": "interrupted",
        "cancelled": "cancelled",
        "error": "failed",
        "failed": "failed",
        "timeout": "timed_out",
        "timed_out": "timed_out",
    }.get(end_reason, "completed")
    return {
        "turn_id": None,
        "task_id": None,
        "status": "completed" if lineage_only else status,
        "exit_reason": None if lineage_only else (end_reason or None),
        "started_at_utc": utc_iso(started),
        "ended_at_utc": utc_iso(ended),
        # Message persistence timestamps are not turn boundaries: duration is unmeasured.
        "duration_s": None,
        "llm_wall_s": None,
        "tool_wall_s": None,
        "tool_aggregate_s": None,
        "compression_wall_s": None,
        "delegation_wall_s": None,
        "backoff_wall_s": None,
        "runtime_overhead_s": None,
        "api_calls": None,
        "retries": None,
        "reconnects": None,
        "stalls": None,
        "tool_calls": None,
        "tool_failures": None,
        "ttfc_s": None,
        "ttft_s": None,
        "generation_s": None,
        "output_tok_per_s": None,
        "tokens": None,
        "error": None,
        "historical": True,
    }


def _first_async_dispatch(db: _Db | None, session_id: str | None) -> float | None:
    """Earliest ``async_delegations.dispatched_at`` for *session_id* (None when unknown)."""
    if db is None or not session_id or not db.has_table("async_delegations"):
        return None
    columns = db.columns("async_delegations")
    if "dispatched_at" not in columns:
        return None
    id_column = "origin_session_id" if "origin_session_id" in columns else "origin_session"
    if id_column not in columns:
        return None
    where = [f"{id_column} = ?"]
    params: list[Any] = [session_id]
    if "parent_session_id" in columns:
        where.append("parent_session_id = ?")
        params.append(session_id)
    row = db.one(
        f"SELECT MIN(dispatched_at) AS dispatched_at FROM async_delegations WHERE {' OR '.join(where)}",
        params,
    )
    return _non_negative((row or {}).get("dispatched_at"))


def _first_delegation_facts(
    *,
    snapshot: Mapping[str, Any],
    session_row: Mapping[str, Any] | None,
    turns: Sequence[Mapping[str, Any]],
    telemetry_children: Sequence[Mapping[str, Any]],
    requests: Sequence[Mapping[str, Any]],
    db_dispatch: float | None,
    user_message_times: Sequence[float],
) -> dict[str, Any] | None:
    """First-delegation timing/provenance; ``None`` when no delegation ever occurred."""
    dispatch: float | None = None
    for child in telemetry_children:
        candidate = _finite(child.get("_raw_dispatched_utc"))
        if candidate is not None and (dispatch is None or candidate < dispatch):
            dispatch = candidate
    telemetry_dispatch = dispatch
    if db_dispatch is not None and (dispatch is None or db_dispatch < dispatch):
        dispatch = db_dispatch

    telemetry_time = _non_negative(snapshot.get("time_to_first_delegation_s"))
    telemetry_turn = _non_negative(snapshot.get("turn_to_first_delegation_s"))
    pre_calls = None
    if requests:
        pre_calls = 0
    if dispatch is None:
        if telemetry_time is None and telemetry_turn is None:
            return None
        return {
            "time_to_first_delegation_s": telemetry_time,
            "turn_to_first_delegation_s": telemetry_turn,
            "pre_delegation_api_calls": pre_calls or 0,
        }

    started = _finite((session_row or {}).get("started_at")) or _finite(snapshot.get("session_started_utc"))
    if dispatch == telemetry_dispatch and telemetry_time is not None:
        time_to_first = telemetry_time
    elif started is not None and dispatch >= started:
        time_to_first = dispatch - started
    else:
        time_to_first = None

    if telemetry_turn is not None:
        turn_to_first = telemetry_turn
    else:
        turn_start: float | None = None
        for turn in turns:
            start = _finite(turn.get("_raw_started_utc"))
            if start is None or start > dispatch:
                continue
            end = _finite(turn.get("_raw_ended_utc"))
            if end is None or end >= dispatch:
                turn_start = start if turn_start is None else max(turn_start, start)
            elif turn_start is None:
                turn_start = start
        if turn_start is None:
            prior = [ts for ts in user_message_times if ts <= dispatch]
            if prior:
                turn_start = prior[-1]
        if turn_start is not None and dispatch >= turn_start:
            turn_to_first = dispatch - turn_start
        else:
            turn_to_first = None

    pre_calls = None
    if requests:
        pre_calls = 0
        for request in requests:
            role = str(request.get("role") or "direct")
            if role in ("delegated", "auxiliary"):
                continue
            started_at = _finite(request.get("_raw_started_utc"))
            if started_at is not None and started_at <= dispatch:
                pre_calls += 1
    return {
        "time_to_first_delegation_s": time_to_first,
        "turn_to_first_delegation_s": turn_to_first,
        "pre_delegation_api_calls": pre_calls or 0,
    }


_USAGE_COLUMNS = (
    "session_id",
    "model",
    "billing_provider",
    "billing_base_url",
    "billing_mode",
    "task",
    "api_call_count",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "estimated_cost_usd",
    "actual_cost_usd",
    "cost_status",
    "cost_source",
)


def _usage_select(db: _Db) -> str:
    parts: list[str] = []
    for column in _USAGE_COLUMNS:
        if db.has_column("session_model_usage", column):
            parts.append(f'"{column}" AS "{column}"')
        elif column in (
            "model",
            "billing_provider",
            "billing_base_url",
            "billing_mode",
            "cost_status",
            "cost_source",
            "reasoning_tokens",
            "estimated_cost_usd",
            "actual_cost_usd",
        ):
            parts.append(f"NULL AS \"{column}\"")
        else:
            parts.append(f"0 AS \"{column}\"")
    return ", ".join(parts)


def _chunks(ids: Sequence[str], size: int = 300) -> Iterable[list[str]]:
    for start in range(0, len(ids), size):
        yield list(ids[start : start + size])


def _model_usage_rows(db: _Db, ids: Sequence[str]) -> list[dict[str, Any]]:
    if not ids or not db.has_table("session_model_usage"):
        return []
    select = _usage_select(db)
    rows: list[dict[str, Any]] = []
    for chunk in _chunks(ids):
        placeholders = ",".join("?" * len(chunk))
        rows.extend(
            db.rows(
                f"SELECT {select} FROM session_model_usage WHERE session_id IN ({placeholders})",
                chunk,
            )
        )
    return rows


def _session_aggregate_rows(db: _Db, ids: Sequence[str], own_ids: Sequence[str]) -> list[dict[str, Any]]:
    """Legacy fallback when ``session_model_usage`` does not exist: per-session totals."""
    if not ids or not db.has_table("sessions"):
        return []
    own_set = set(own_ids)
    rows: list[dict[str, Any]] = []
    for chunk in _chunks(ids):
        for row in db.rows(
            "SELECT * FROM sessions WHERE id IN (" + ",".join("?" * len(chunk)) + ")", chunk
        ):
            sid = str(row.get("id") or "")
            if not sid:
                continue
            role = "direct" if sid in own_set else "delegated"
            # A legacy/newly-migrated sessions row with NULL token columns carries no usage
            # fact at all -- report "unavailable" instead of fabricating zero tokens.
            unmeasured = row.get("input_tokens") is None and row.get("output_tokens") is None
            rows.append(
                {
                    "session_id": sid,
                    "model": row.get("model"),
                    "billing_provider": row.get("billing_provider"),
                    "billing_base_url": row.get("billing_base_url"),
                    "billing_mode": row.get("billing_mode"),
                    "task": "",
                    "api_call_count": row.get("api_call_count"),
                    "input_tokens": row.get("input_tokens"),
                    "output_tokens": row.get("output_tokens"),
                    "cache_read_tokens": row.get("cache_read_tokens"),
                    "cache_write_tokens": row.get("cache_write_tokens"),
                    "reasoning_tokens": row.get("reasoning_tokens"),
                    "estimated_cost_usd": row.get("estimated_cost_usd"),
                    "actual_cost_usd": row.get("actual_cost_usd"),
                    "cost_status": row.get("cost_status"),
                    "cost_source": row.get("cost_source"),
                    "_forced_role": role,
                    "_unmeasured_tokens": unmeasured,
                }
            )
    return rows


def _row_role(row: Mapping[str, Any], own_set: set[str], delegated_set: set[str]) -> str | None:
    forced = row.get("_forced_role")
    if forced:
        return str(forced)
    sid = str(row.get("session_id") or "")
    if sid in delegated_set:
        return "delegated"
    if sid in own_set:
        return "auxiliary" if str(row.get("task") or "").strip() else "direct"
    return None


def _pending_rows(store: Any, own_set: set[str], delegated_set: set[str]) -> tuple[list[dict[str, Any]], bool]:
    """Read (never drain) queued token deltas; returns (rows, queue_is_readable)."""
    if store is None:
        return [], False
    queue = getattr(store, "_token_queue", None)
    if queue is None:
        return [], False
    try:
        entries = list(queue)
    except TypeError:
        return [], False
    rows: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            continue
        sid, kwargs = entry
        sid = str(sid or "")
        if sid not in own_set and sid not in delegated_set:
            continue
        if not isinstance(kwargs, Mapping) or kwargs.get("absolute"):
            continue
        task = str(kwargs.get("task") or "")
        rows.append(
            {
                "session_id": sid,
                "model": kwargs.get("model"),
                "billing_provider": kwargs.get("billing_provider"),
                "billing_base_url": kwargs.get("billing_base_url"),
                "billing_mode": kwargs.get("billing_mode"),
                "task": task,
                "api_call_count": kwargs.get("api_call_count", 1),
                "input_tokens": kwargs.get("input_tokens", 0),
                "output_tokens": kwargs.get("output_tokens", 0),
                "cache_read_tokens": kwargs.get("cache_read_tokens", 0),
                "cache_write_tokens": kwargs.get("cache_write_tokens", 0),
                "reasoning_tokens": kwargs.get("reasoning_tokens"),
                "estimated_cost_usd": kwargs.get("estimated_cost_usd"),
                "actual_cost_usd": kwargs.get("actual_cost_usd"),
                "cost_status": kwargs.get("cost_status"),
                "cost_source": kwargs.get("cost_source"),
                "_pending": True,
            }
        )
    return rows, True


def _live_request_rows(requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for request in requests:
        if not isinstance(request, Mapping):
            continue
        role = str(request.get("role") or "direct")
        if role in ("fallback", ""):
            role = "direct"
        if role not in _ROLE_ORDER:
            role = "direct"
        if request.get("usage_available") is False:
            continue
        uncached = _int_or_none(request.get("uncached_input_tokens"))
        cache_read = _int_or_none(request.get("cache_read_tokens"))
        cache_write = _int_or_none(request.get("cache_write_tokens"))
        output = _int_or_none(request.get("output_tokens"))
        reasoning = _int_or_none(request.get("reasoning_tokens"))
        if all(v in (None, 0) for v in (uncached, cache_read, cache_write, output, reasoning)):
            continue
        rows.append(
            {
                "session_id": str(request.get("session_id") or ""),
                "model": request.get("model"),
                "billing_provider": request.get("provider"),
                "billing_base_url": None,
                "billing_mode": request.get("billing_mode"),
                "task": str(request.get("task") or ""),
                "api_call_count": 1,
                "input_tokens": uncached,
                "output_tokens": output,
                "cache_read_tokens": cache_read,
                "cache_write_tokens": cache_write,
                "reasoning_tokens": reasoning,
                "estimated_cost_usd": None,
                "actual_cost_usd": None,
                "cost_status": None,
                "cost_source": None,
                "_role": role,
                "_live": True,
                "_started_utc": _finite(request.get("_raw_started_utc")),
                "_ended_utc": _finite(request.get("_raw_ended_utc")),
            }
        )
    return rows


def _counter_row(agent: Any) -> dict[str, Any] | None:
    """Fallback usage row from the agent's cumulative session counters."""
    if agent is None:
        return None
    api_calls = _int_or_zero(getattr(agent, "session_api_calls", 0))
    uncached = _int_or_zero(getattr(agent, "session_input_tokens", 0))
    output = _int_or_zero(getattr(agent, "session_output_tokens", 0))
    cache_read = _int_or_zero(getattr(agent, "session_cache_read_tokens", 0))
    cache_write = _int_or_zero(getattr(agent, "session_cache_write_tokens", 0))
    reasoning = _int_or_none(getattr(agent, "session_reasoning_tokens", None))
    if api_calls == 0 and not any((uncached, output, cache_read, cache_write, reasoning)):
        return None
    status = getattr(agent, "session_cost_status", None)
    estimated = _finite(getattr(agent, "session_estimated_cost_usd", None))
    return {
        "session_id": str(getattr(agent, "session_id", "") or ""),
        "model": getattr(agent, "model", None),
        "billing_provider": getattr(agent, "provider", None),
        "billing_base_url": getattr(agent, "base_url", None),
        "billing_mode": getattr(agent, "billing_mode", None),
        "task": "",
        "api_call_count": api_calls,
        "input_tokens": uncached,
        "output_tokens": output,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "reasoning_tokens": reasoning,
        "estimated_cost_usd": estimated,
        "actual_cost_usd": None,
        "cost_status": status,
        "cost_source": getattr(agent, "session_cost_source", None),
        "_role": "direct",
        "_live": True,
    }


def _bucket_from_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    calls = sum(_int_or_zero(row.get("api_call_count")) for row in rows)
    if rows and all(row.get("_unmeasured_tokens") for row in rows):
        # NULL token columns are missing usage, not a measured zero.
        return build_token_bucket(api_calls=calls, available=False)
    reasoning_values = [row.get("reasoning_tokens") for row in rows]
    any_reasoning = any(value is not None for value in reasoning_values)
    return build_token_bucket(
        api_calls=calls,
        uncached_input_tokens=sum(_int_or_zero(row.get("input_tokens")) for row in rows),
        cache_read_tokens=sum(_int_or_zero(row.get("cache_read_tokens")) for row in rows),
        cache_write_tokens=sum(_int_or_zero(row.get("cache_write_tokens")) for row in rows),
        output_tokens=sum(_int_or_zero(row.get("output_tokens")) for row in rows),
        reasoning_tokens=(
            sum(_int_or_zero(row.get("reasoning_tokens")) for row in rows if row.get("reasoning_tokens") is not None)
            if any_reasoning
            else None
        ),
        available=bool(rows),
    )


#: Session columns stamped by a real write, newest first. ``started_at`` is deliberately not
#: part of the reliable set: a resumed session's row keeps its original start, so it cannot
#: tell whether a live call was already flushed.
_WATERMARK_SESSION_COLUMNS = ("updated_at", "last_updated_at", "last_activity_at", "ended_at")


def _scope_watermark(db: _Db | None, ids: Sequence[str], *, direct_only: bool) -> float | None:
    """Latest persisted timestamp for *ids*' usage scope, or ``None`` when unusable.

    ``session_model_usage.last_seen`` is the per-call flush stamp; the ``sessions`` write
    stamps (``updated_at``/``last_updated_at``/``last_activity_at``/``ended_at``) cover
    legacy rows that never recorded ``last_seen``.  A database that only knows
    ``sessions.started_at`` cannot prove anything about live calls, so it returns ``None``
    and the caller falls back to a residual (max-style) reconciliation.
    """
    if db is None or not ids:
        return None
    values: list[float] = []
    for chunk in _chunks(list(ids)):
        placeholders = ",".join("?" * len(chunk))
        if db.has_table("session_model_usage") and db.has_column("session_model_usage", "last_seen"):
            where = [f"session_id IN ({placeholders})"]
            if direct_only and db.has_column("session_model_usage", "task"):
                where.append("COALESCE(task, '') = ''")
            try:
                for row in db.rows(
                    "SELECT MAX(last_seen) AS watermark FROM session_model_usage WHERE "
                    + " AND ".join(where),
                    chunk,
                ):
                    value = _finite((row or {}).get("watermark"))
                    if value is not None:
                        values.append(value)
            except sqlite3.DatabaseError:
                pass
        if db.has_table("sessions"):
            columns = db.columns("sessions")
            for column in _WATERMARK_SESSION_COLUMNS:
                if column not in columns:
                    continue
                try:
                    row = db.one(
                        f'SELECT MAX("{column}") AS watermark FROM sessions WHERE id IN ({placeholders})',
                        chunk,
                    )
                except sqlite3.DatabaseError:
                    continue
                value = _finite((row or {}).get("watermark"))
                if value is not None:
                    values.append(value)
    return max(values) if values else None


def _row_live_timestamp(row: Mapping[str, Any]) -> float | None:
    """The instant a live usage row completed (falling back to when it started)."""
    ended = _finite(row.get("_ended_utc"))
    if ended is not None:
        return ended
    return _finite(row.get("_started_utc"))


def _post_watermark_rows(
    rows: Sequence[Mapping[str, Any]], watermark: float | None
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Split live rows into (strictly newer than *watermark*, untimestamped)."""
    if watermark is None:
        return [], list(rows)
    threshold = watermark + 1e-6
    newer: list[Mapping[str, Any]] = []
    untimestamped: list[Mapping[str, Any]] = []
    for row in rows:
        stamp = _row_live_timestamp(row)
        if stamp is None:
            untimestamped.append(row)
        elif stamp > threshold:
            newer.append(row)
    return newer, untimestamped


def _residual_bucket(live: Mapping[str, Any], persisted: Mapping[str, Any]) -> dict[str, Any]:
    """Element-wise ``max(0, live - persisted)``: the live tail not already in the DB."""
    if not live.get("available"):
        return build_token_bucket(api_calls=0, available=False)
    return build_token_bucket(
        api_calls=max(
            0, _int_or_zero(live.get("api_calls")) - _int_or_zero(persisted.get("api_calls"))
        ),
        uncached_input_tokens=max(
            0,
            _int_or_zero(live.get("uncached_input_tokens"))
            - _int_or_zero(persisted.get("uncached_input_tokens")),
        ),
        cache_read_tokens=max(
            0, _int_or_zero(live.get("cache_read_tokens")) - _int_or_zero(persisted.get("cache_read_tokens"))
        ),
        cache_write_tokens=max(
            0, _int_or_zero(live.get("cache_write_tokens")) - _int_or_zero(persisted.get("cache_write_tokens"))
        ),
        output_tokens=max(
            0, _int_or_zero(live.get("output_tokens")) - _int_or_zero(persisted.get("output_tokens"))
        ),
        reasoning_tokens=_residual_optional(live.get("reasoning_tokens"), persisted.get("reasoning_tokens")),
        available=True,
    )


def _residual_optional(live: Any, persisted: Any) -> int | None:
    if live is None:
        return None
    return max(0, _int_or_zero(live) - _int_or_zero(persisted))


def _residual_row(
    bucket: Mapping[str, Any],
    *,
    role: str,
    session_id: str | None,
    agent: Any,
) -> dict[str, Any] | None:
    """Synthetic usage row carrying only the post-DB live residual (never a cost)."""
    if not bucket.get("available"):
        return None
    fields = {
        "uncached_input_tokens": _int_or_zero(bucket.get("uncached_input_tokens")),
        "cache_read_tokens": _int_or_zero(bucket.get("cache_read_tokens")),
        "cache_write_tokens": _int_or_zero(bucket.get("cache_write_tokens")),
        "output_tokens": _int_or_zero(bucket.get("output_tokens")),
    }
    calls = _int_or_zero(bucket.get("api_calls"))
    if calls == 0 and not any(fields.values()):
        return None
    return {
        "session_id": session_id,
        "model": getattr(agent, "model", None) if agent is not None else None,
        "billing_provider": getattr(agent, "provider", None) if agent is not None else None,
        "billing_base_url": None,
        "billing_mode": getattr(agent, "billing_mode", None) if agent is not None else None,
        "task": "",
        "api_call_count": calls,
        "input_tokens": fields["uncached_input_tokens"],
        "output_tokens": fields["output_tokens"],
        "cache_read_tokens": fields["cache_read_tokens"],
        "cache_write_tokens": fields["cache_write_tokens"],
        "reasoning_tokens": None,
        "estimated_cost_usd": None,
        "actual_cost_usd": None,
        "cost_status": None,
        "cost_source": None,
        "_role": role,
    }


def _bucket_has_usage(bucket: Mapping[str, Any]) -> bool:
    """True when *bucket* carries at least one measured call or token."""
    if not bucket.get("available"):
        return False
    if _int_or_zero(bucket.get("api_calls")):
        return True
    return any(
        _int_or_zero(bucket.get(field))
        for field in ("uncached_input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
    )


def _reconcile_bucket(
    persisted: dict[str, Any],
    pending: dict[str, Any],
    live: dict[str, Any],
    *,
    queue_readable: bool,
) -> dict[str, Any]:
    """Combine DB, queued deltas, and live telemetry without double counting."""
    if not queue_readable:
        total = _add_buckets(persisted, live)
        return total
    base = _add_buckets(persisted, pending)
    if not live.get("available"):
        return base
    if not base.get("available"):
        return live
    # Absorb a completed request whose delta has not reached the queue yet.
    return build_token_bucket(
        api_calls=max(int(base.get("api_calls") or 0), int(live.get("api_calls") or 0)),
        uncached_input_tokens=max(
            int(base.get("uncached_input_tokens") or 0), int(live.get("uncached_input_tokens") or 0)
        ),
        cache_read_tokens=max(int(base.get("cache_read_tokens") or 0), int(live.get("cache_read_tokens") or 0)),
        cache_write_tokens=max(int(base.get("cache_write_tokens") or 0), int(live.get("cache_write_tokens") or 0)),
        output_tokens=max(int(base.get("output_tokens") or 0), int(live.get("output_tokens") or 0)),
        reasoning_tokens=_max_optional(base.get("reasoning_tokens"), live.get("reasoning_tokens")),
        available=True,
    )


def _max_optional(left: Any, right: Any) -> int | None:
    if left is None and right is None:
        return None
    return max(_int_or_zero(left), _int_or_zero(right))


def _add_buckets(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    if not left.get("available") and not right.get("available"):
        return build_token_bucket(
            api_calls=_int_or_zero(left.get("api_calls")) + _int_or_zero(right.get("api_calls")),
            available=False,
        )
    if not left.get("available"):
        return dict(right)
    if not right.get("available"):
        return dict(left)
    return build_token_bucket(
        api_calls=_int_or_zero(left.get("api_calls")) + _int_or_zero(right.get("api_calls")),
        uncached_input_tokens=_int_or_zero(left.get("uncached_input_tokens"))
        + _int_or_zero(right.get("uncached_input_tokens")),
        cache_read_tokens=_int_or_zero(left.get("cache_read_tokens")) + _int_or_zero(right.get("cache_read_tokens")),
        cache_write_tokens=_int_or_zero(left.get("cache_write_tokens"))
        + _int_or_zero(right.get("cache_write_tokens")),
        output_tokens=_int_or_zero(left.get("output_tokens")) + _int_or_zero(right.get("output_tokens")),
        reasoning_tokens=_sum_optional(left.get("reasoning_tokens"), right.get("reasoning_tokens")),
        available=True,
    )


def _sum_optional(left: Any, right: Any) -> int | None:
    values = [v for v in (left, right) if v is not None]
    if not values:
        return None
    return sum(_int_or_zero(v) for v in values)


def _bucket_with_api_calls(bucket: Mapping[str, Any], api_calls: int) -> dict[str, Any]:
    """Copy *bucket* with ``api_calls`` raised to *api_calls* (token facts untouched)."""
    if not bucket.get("available"):
        return build_token_bucket(api_calls=api_calls, available=False)
    return build_token_bucket(
        api_calls=api_calls,
        uncached_input_tokens=_int_or_zero(bucket.get("uncached_input_tokens")),
        cache_read_tokens=_int_or_zero(bucket.get("cache_read_tokens")),
        cache_write_tokens=_int_or_zero(bucket.get("cache_write_tokens")),
        output_tokens=_int_or_zero(bucket.get("output_tokens")),
        reasoning_tokens=(
            None if bucket.get("reasoning_tokens") is None else _int_or_zero(bucket.get("reasoning_tokens"))
        ),
        available=True,
    )


def _direct_api_attempts(
    turns: Sequence[Mapping[str, Any]],
    requests: Sequence[Mapping[str, Any]],
    stored_rows: Sequence[Mapping[str, Any]],
    totals: Mapping[str, Mapping[str, Any]],
) -> int:
    """Best-effort count of direct API request attempts across DB, live requests, and turns."""
    stored = sum(_int_or_zero(row.get("api_call_count")) for row in stored_rows)
    live_direct = 0
    split = bool(
        _int_or_zero((totals.get("auxiliary") or {}).get("api_calls"))
        or _int_or_zero((totals.get("delegated") or {}).get("api_calls"))
    )
    for request in requests:
        role = str(request.get("role") or "direct").strip().lower()
        if role in ("", "fallback", "direct"):
            live_direct += 1
        elif role in _ROLE_ORDER:
            split = True
    # A turn's api_calls aggregate mixes coordinator and auxiliary requests once an aux/delegated
    # split exists, so only use it while the turn is exclusively direct.
    turn_calls = 0 if split else sum(_int_or_zero(turn.get("api_calls")) for turn in turns)
    return max(stored, live_direct, turn_calls)


# ---------------------------------------------------------------------------
# cost provenance
# ---------------------------------------------------------------------------


class _CostAgg:
    """Accumulates disjoint per-row cost facts while preserving provenance."""

    def __init__(self) -> None:
        self.actual_sum = 0.0
        self.estimated_sum = 0.0
        self.actual_known = False
        self.estimated_known = False
        self.included = False
        self.unknown = False
        self.source: str | None = None

    def add_row(self, row: Mapping[str, Any]) -> None:
        status = (_text(row.get("cost_status")) or "").lower()
        actual = _non_negative(row.get("actual_cost_usd"))
        estimated = _non_negative(row.get("estimated_cost_usd"))
        billing_mode = normalize_billing_mode(row.get("billing_mode"))
        source = _text(row.get("cost_source"))
        if source and self.source is None:
            self.source = source

        if status in _INCLUDED_STATUSES or (not status and billing_mode == "subscription"):
            self.included = True
            return
        if status in _ACTUAL_STATUSES and actual is not None:
            self.actual_sum += actual
            self.actual_known = True
            return
        if actual is not None and actual > 0:
            self.actual_sum += actual
            self.actual_known = True
            return
        if status == "unknown":
            self.unknown = True
            return
        if status == "estimated" and estimated is not None:
            self.estimated_sum += estimated
            self.estimated_known = True
            return
        if estimated is not None and estimated > 0:
            self.estimated_sum += estimated
            self.estimated_known = True
            return
        if actual is not None and actual == 0 and status in _ACTUAL_STATUSES:
            self.actual_known = True
            return
        if estimated is not None and estimated == 0 and status == "estimated":
            self.estimated_known = True
            return
        self.unknown = True

    def add(self, other: _CostAgg) -> None:
        self.actual_sum += other.actual_sum
        self.estimated_sum += other.estimated_sum
        self.actual_known = self.actual_known or other.actual_known
        self.estimated_known = self.estimated_known or other.estimated_known
        self.included = self.included or other.included
        self.unknown = self.unknown or other.unknown
        if self.source is None:
            self.source = other.source

    @property
    def status(self) -> str:
        parts: list[str] = []
        if self.actual_known:
            parts.append("actual")
        if self.estimated_known:
            parts.append("estimated")
        if self.included:
            parts.append("included")
        if not parts:
            return "unknown"
        if self.unknown:
            return "mixed"
        if len(parts) == 1:
            return parts[0]
        return "mixed"

    def to_dict(self) -> dict[str, Any]:
        status = self.status
        actual = self.actual_sum if self.actual_known else None
        estimated = self.estimated_sum if self.estimated_known else None
        display: float | None
        if actual is None and estimated is None:
            display = 0.0 if self.included and status != "unknown" else None
        else:
            display = (actual or 0.0) + (estimated or 0.0)
        return {
            "actual_usd": actual,
            "estimated_usd": estimated,
            "display_usd": display,
            "status": status,
        }


def _cost_for_rows(rows: Sequence[Mapping[str, Any]]) -> _CostAgg:
    agg = _CostAgg()
    for row in rows:
        agg.add_row(row)
    return agg


def _merge_cost_aggs(aggs: Sequence[_CostAgg]) -> _CostAgg:
    merged = _CostAgg()
    for agg in aggs:
        merged.add(agg)
    return merged


# ---------------------------------------------------------------------------
# telemetry helpers
# ---------------------------------------------------------------------------


def _telemetry_snapshot(agent: Any, now_mono: float | None, now_utc: float | None) -> dict[str, Any]:
    if agent is None:
        return {}
    recorder = getattr(agent, "_session_telemetry", None)
    snapshot = getattr(recorder, "snapshot", None)
    if not callable(snapshot):
        return {}
    kwargs: dict[str, Any] = {}
    if now_mono is not None:
        kwargs["now_mono"] = now_mono
    if now_utc is not None:
        kwargs["now_utc"] = now_utc
    try:
        result = snapshot(**kwargs)
    except TypeError:
        try:
            result = snapshot()
        except Exception:
            return {}
    except Exception:
        return {}
    try:
        return dict(result) if isinstance(result, Mapping) else {}
    except Exception:
        return {}


def _records(snapshot: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = snapshot.get(key)
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _turn_view(turn: Mapping[str, Any]) -> dict[str, Any]:
    tokens = turn.get("tokens")
    return {
        "turn_id": _text(turn.get("turn_id")),
        "task_id": _text(turn.get("task_id")),
        "status": _text(turn.get("status")) or "unknown",
        "exit_reason": _text(turn.get("exit_reason")),
        "started_at_utc": utc_iso(_finite(turn.get("started_at_utc"))),
        "ended_at_utc": utc_iso(_finite(turn.get("ended_at_utc"))),
        "duration_s": _non_negative(turn.get("duration_s")),
        "llm_wall_s": _non_negative(turn.get("llm_wall_s")),
        "tool_wall_s": _non_negative(turn.get("tool_wall_s")),
        "tool_aggregate_s": _non_negative(turn.get("tool_aggregate_s")),
        "compression_wall_s": _non_negative(turn.get("compression_wall_s")),
        "delegation_wall_s": _non_negative(turn.get("delegation_wall_s")),
        "backoff_wall_s": _non_negative(turn.get("backoff_wall_s")),
        "runtime_overhead_s": _non_negative(turn.get("runtime_overhead_s")),
        "api_calls": _int_or_zero(turn.get("api_calls")),
        "retries": _int_or_zero(turn.get("retries")),
        "reconnects": _int_or_zero(turn.get("reconnects")),
        "stalls": _int_or_zero(turn.get("stalls")),
        "tool_calls": _int_or_zero(turn.get("tool_calls")),
        "tool_failures": _int_or_zero(turn.get("tool_failures")),
        "ttfc_s": _non_negative(turn.get("ttfc_s")),
        "ttft_s": _non_negative(turn.get("ttft_s")),
        "generation_s": _non_negative(turn.get("generation_s")),
        "output_tok_per_s": _non_negative(turn.get("output_tok_per_s")),
        "tokens": dict(tokens) if isinstance(tokens, Mapping) else None,
        "error": _sanitize(turn.get("error")),
        "_raw_started_utc": _finite(turn.get("started_at_utc")),
        "_raw_ended_utc": _finite(turn.get("ended_at_utc")),
    }


def _request_view(request: Mapping[str, Any]) -> dict[str, Any]:
    provider = normalize_provider(request.get("provider"))
    return {
        "request_id": _text(request.get("request_id")),
        "turn_id": _text(request.get("turn_id")),
        "role": _text(request.get("role")) or "direct",
        "task": _text(request.get("task")) or "",
        "model": normalize_model(request.get("model")),
        "provider": provider,
        "api_mode": _text(request.get("api_mode")),
        "streaming": bool(request.get("streaming")),
        "attempt": _int_or_zero(request.get("attempt")) or 1,
        "started_at_utc": utc_iso(_finite(request.get("started_at_utc"))),
        "ended_at_utc": utc_iso(_finite(request.get("ended_at_utc"))),
        "latency_s": _non_negative(request.get("latency_s")),
        "ttfc_s": _non_negative(request.get("ttfc_s")),
        "ttft_s": _non_negative(request.get("ttft_s")),
        "generation_s": _non_negative(request.get("generation_s")),
        "chunk_count": _int_or_zero(request.get("chunk_count")),
        "stall_count": _int_or_zero(request.get("stall_count")),
        "max_inter_chunk_gap_s": _non_negative(request.get("max_inter_chunk_gap_s")),
        "inter_chunk_gaps_s": [
            v
            for v in (
                _non_negative(gap)
                for gap in (request.get("inter_chunk_gaps_s") or [])
                if isinstance(request.get("inter_chunk_gaps_s"), (list, tuple))
            )
            if v is not None
        ],
        "status": _text(request.get("status")) or "unknown",
        "http_status": _int_or_none(request.get("http_status")),
        "finish_reason": _text(request.get("finish_reason")),
        "usage_available": bool(request.get("usage_available", False)),
        "uncached_input_tokens": _int_or_none(request.get("uncached_input_tokens")),
        "cache_read_tokens": _int_or_none(request.get("cache_read_tokens")),
        "cache_write_tokens": _int_or_none(request.get("cache_write_tokens")),
        "output_tokens": _int_or_none(request.get("output_tokens")),
        "reasoning_tokens": _int_or_none(request.get("reasoning_tokens")),
        "error_type": _sanitize(request.get("error_type"), max_chars=120),
        "error": _sanitize(request.get("error")),
        "_raw_started_utc": _finite(request.get("started_at_utc")),
        "_raw_ended_utc": _finite(request.get("ended_at_utc")),
    }


def _throughput(
    requests: Sequence[Mapping[str, Any]], duration_key: str, *, streaming_only: bool
) -> tuple[float | None, int]:
    numerator = 0
    denominator = 0.0
    count = 0
    for request in requests:
        if streaming_only and not request.get("streaming"):
            continue
        output = _non_negative(request.get("output_tokens"))
        duration = _non_negative(request.get(duration_key))
        if output is None or duration is None or output <= 0 or duration <= 0:
            continue
        numerator += int(output)
        denominator += duration
        count += 1
    if denominator <= 0 or count == 0:
        return None, count
    return numerator / denominator, count


def _intervals_utc(
    records: Sequence[Mapping[str, Any]],
    start_key: str,
    end_key: str,
    now_utc: float,
    window_start: float | None,
) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for record in records:
        start = _finite(record.get(start_key))
        if start is None:
            continue
        end = _finite(record.get(end_key))
        if end is None:
            end = now_utc
        end = max(end, start)
        if window_start is not None and start < window_start:
            start = window_start
        if now_utc > start:
            end = min(end, now_utc)
        intervals.append((start, max(start, end)))
    return intervals


def _child_view(child: Mapping[str, Any], index: int) -> dict[str, Any]:
    tokens = child.get("tokens")
    estimated = _non_negative(child.get("estimated_cost_usd"))
    actual = _non_negative(child.get("actual_cost_usd"))
    status = _text(child.get("cost_status"))
    return {
        "subagent_id": _text(child.get("subagent_id")),
        "child_session_id": _text(child.get("child_session_id")),
        "parent_session_id": _text(child.get("parent_session_id")),
        "batch_id": _text(child.get("batch_id")),
        "task_index": _int_or_none(child.get("task_index")),
        "role": _text(child.get("role")) or "",
        "depth": _int_or_zero(child.get("depth")),
        "model": normalize_model(child.get("model")),
        "provider": normalize_provider(child.get("provider")),
        "status": _text(child.get("status")) or "unknown",
        "exit_reason": _text(child.get("exit_reason")),
        "truncated": bool(child.get("truncated"))
        or _text(child.get("exit_reason")) == "max_iterations",
        "started_at_utc": utc_iso(_finite(child.get("started_at_utc"))),
        "ended_at_utc": utc_iso(_finite(child.get("ended_at_utc"))),
        "duration_s": _non_negative(child.get("duration_s")),
        "queue_wait_s": _non_negative(child.get("queue_wait_s")),
        "startup_overhead_s": _non_negative(child.get("startup_overhead_s")),
        "api_calls": _int_or_zero(child.get("api_calls")),
        "tool_calls": _int_or_zero(child.get("tool_calls")),
        "tokens": dict(tokens) if isinstance(tokens, Mapping) else None,
        "estimated_cost_usd": estimated,
        "actual_cost_usd": actual,
        "cost_status": status,
        "error": _sanitize(child.get("error")),
        "_raw_started_utc": _finite(child.get("started_at_utc")),
        "_raw_ended_utc": _finite(child.get("ended_at_utc")),
        "_raw_dispatched_utc": _finite(child.get("dispatched_at_utc")),
        "_index": index,
    }


def _in_memory_child_rows(
    children: Sequence[Mapping[str, Any]],
    accounted_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Usage rows for live children whose tokens are not already in *accounted_rows*.

    Each child is compared with the persisted/pending rows carrying its ``child_session_id``.
    Only the positive difference (live bucket minus already-accounted bucket) is returned, so
    a flushed child with the same totals contributes nothing while an in-memory/unflushed
    child contributes its full usage.  Cost joins only when the persisted rows carry none.
    """
    by_session: dict[str, list[Mapping[str, Any]]] = {}
    for row in accounted_rows:
        sid = str(row.get("session_id") or "")
        if sid:
            by_session.setdefault(sid, []).append(row)

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for child in children:
        tokens = child.get("tokens")
        if not isinstance(tokens, Mapping) or not tokens.get("available"):
            continue
        cid = str(child.get("child_session_id") or "")
        key = cid or f"subagent:{child.get('subagent_id') or ''}"
        if key in seen:
            continue
        seen.add(key)
        existing = by_session.get(cid, []) if cid else []
        existing_bucket = _bucket_from_rows(existing)
        fields = {
            field: max(
                0,
                _int_or_zero(tokens.get(field)) - _int_or_zero(existing_bucket.get(field)),
            )
            for field in (
                "uncached_input_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "output_tokens",
            )
        }
        calls = max(
            0, _int_or_zero(child.get("api_calls")) - _int_or_zero(existing_bucket.get("api_calls"))
        )
        cost = _cost_for_rows(existing)
        add_cost = cost.status == "unknown"
        estimated = _finite(child.get("estimated_cost_usd")) if add_cost else None
        actual = _finite(child.get("actual_cost_usd")) if add_cost else None
        if calls == 0 and not any(fields.values()) and not (estimated or actual):
            continue
        rows.append(
            {
                "session_id": cid,
                "model": child.get("model"),
                "billing_provider": child.get("provider"),
                "billing_base_url": None,
                "billing_mode": None,
                "task": "",
                "api_call_count": calls,
                "input_tokens": fields["uncached_input_tokens"],
                "output_tokens": fields["output_tokens"],
                "cache_read_tokens": fields["cache_read_tokens"],
                "cache_write_tokens": fields["cache_write_tokens"],
                "reasoning_tokens": None,
                "estimated_cost_usd": estimated,
                "actual_cost_usd": actual,
                "cost_status": child.get("cost_status") if add_cost else None,
                "cost_source": None,
                "_role": "delegated",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# section builders
# ---------------------------------------------------------------------------


def _session_section(
    *,
    session_id: str | None,
    agent: Any,
    snapshot: Mapping[str, Any],
    session_row: Mapping[str, Any] | None,
    turns: Sequence[Mapping[str, Any]],
    requests: Sequence[Mapping[str, Any]],
    children: Sequence[Mapping[str, Any]],
    tools_total: int,
    inclusive_calls: int,
    now_utc: float,
    legacy_historical: bool,
) -> dict[str, Any]:
    started = _finite((session_row or {}).get("started_at"))
    telemetry_started = _finite(snapshot.get("session_started_utc"))
    effective_start = started if started is not None else telemetry_started
    ended = _finite((session_row or {}).get("ended_at"))
    age = max(0.0, now_utc - effective_start) if effective_start is not None else None

    turn_intervals = _intervals_utc(turns, "_raw_started_utc", "_raw_ended_utc", now_utc, effective_start)
    child_intervals = _intervals_utc(
        children,
        "_raw_started_utc",
        "_raw_ended_utc",
        now_utc,
        effective_start,
    )
    # Children that only expose a dispatch time still occupy wall time.
    for child in children:
        if _finite(child.get("_raw_started_utc")) is None:
            dispatch = _finite(child.get("_raw_dispatched_utc"))
            end = _finite(child.get("_raw_ended_utc"))
            if dispatch is not None:
                if end is None:
                    duration = _non_negative(child.get("duration_s"))
                    end = dispatch + duration if duration else dispatch
                if effective_start is not None and dispatch < effective_start:
                    dispatch = effective_start
                if end >= dispatch and now_utc > dispatch:
                    child_intervals.append((dispatch, min(end, now_utc)))
    all_intervals = list(turn_intervals) + list(child_intervals)
    active_wall = union_duration(all_intervals) if all_intervals else None
    user_idle = max(0.0, age - active_wall) if (age is not None and active_wall is not None) else None

    completed = sum(1 for turn in turns if turn.get("status") == "completed")
    failed = sum(1 for turn in turns if turn.get("status") in ("failed", "timed_out"))
    interrupted = sum(1 for turn in turns if turn.get("status") in ("interrupted", "cancelled"))
    running = any(turn.get("status") == "running" for turn in turns)
    children_running = any(child.get("status") == "running" for child in children)

    historical_turns = _int_or_zero((session_row or {}).get("_user_message_count"))
    live_turns = len(turns)
    # The live ring is capped at MAX_TURN_RECORDS; the persisted user-message count still knows
    # how many turns the session really had.
    turn_count = max(live_turns, historical_turns) if (live_turns or historical_turns) else 0

    resumed = False
    if started is not None and telemetry_started is not None:
        resumed = telemetry_started > started + 1.0

    model = None
    provider = None
    if agent is not None:
        model = normalize_model(getattr(agent, "model", None))
        provider = normalize_provider(getattr(agent, "provider", None))
    model = model or normalize_model((session_row or {}).get("model"))
    provider = provider or normalize_provider((session_row or {}).get("billing_provider"))

    billing_mode_raw = None
    if agent is not None:
        billing_mode_raw = getattr(agent, "billing_mode", None)
    billing_mode_raw = billing_mode_raw if billing_mode_raw else (session_row or {}).get("billing_mode")
    billing_mode = normalize_billing_mode(billing_mode_raw) if billing_mode_raw else None

    return {
        "session_id": session_id,
        "title": _text((session_row or {}).get("title")) or _text((session_row or {}).get("display_name")),
        "source": _text((session_row or {}).get("source")),
        "profile": _text((session_row or {}).get("profile_name")),
        "model": model,
        "provider": provider,
        "billing_mode": billing_mode,
        "started_at_utc": utc_iso(effective_start),
        "ended_at_utc": utc_iso(ended),
        "session_age_s": age,
        "active_wall_s": active_wall,
        "user_idle_s": user_idle,
        "turn_count": turn_count,
        "completed_turns": completed,
        "failed_turns": failed,
        "interrupted_turns": interrupted,
        "api_calls": _int_or_zero(inclusive_calls) or _int_or_zero((session_row or {}).get("api_call_count")),
        "tool_calls": tools_total,
        "agent_running": bool(running or children_running),
        "resumed": resumed,
        "legacy_historical": legacy_historical,
    }


def _timings_section(
    snapshot: Mapping[str, Any],
    turns: Sequence[Mapping[str, Any]],
    requests: Sequence[Mapping[str, Any]],
    compressions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    inter_gap_samples: list[float] = []
    for request in requests:
        gaps = request.get("inter_chunk_gaps_s")
        if isinstance(gaps, (list, tuple)):
            inter_gap_samples.extend(v for v in (_non_negative(g) for g in gaps) if v is not None)
        else:
            max_gap = _non_negative(request.get("max_inter_chunk_gap_s"))
            if max_gap is not None:
                inter_gap_samples.append(max_gap)

    streaming_rate, streaming_count = _throughput(requests, "generation_s", streaming_only=True)
    e2e_rate, e2e_count = _throughput(requests, "latency_s", streaming_only=False)
    overhead_samples = [
        v for v in (_non_negative(turn.get("runtime_overhead_s")) for turn in turns) if v is not None
    ]
    stall_threshold = _non_negative(snapshot.get("stall_threshold_s"))
    if stall_threshold is None:
        stall_threshold = DEFAULT_STALL_THRESHOLD_S
    measured_requests = [r for r in requests if not r.get("_historical")]
    stall_count: int | None
    if measured_requests:
        stall_count = sum(_int_or_zero(r.get("stall_count")) for r in measured_requests)
    else:
        stall_count = None

    return {
        "turn_duration": compute_distribution(
            [v for v in (_non_negative(t.get("duration_s")) for t in turns) if v is not None]
        ),
        "request_latency": compute_distribution(
            [v for v in (_non_negative(r.get("latency_s")) for r in requests) if v is not None]
        ),
        "ttfc": compute_distribution(
            [
                v
                for v in (
                    _non_negative(r.get("ttfc_s")) for r in requests if r.get("streaming")
                )
                if v is not None
            ]
        ),
        "ttft": compute_distribution(
            [v for v in (_non_negative(r.get("ttft_s")) for r in requests) if v is not None]
        ),
        "generation_duration": compute_distribution(
            [v for v in (_non_negative(r.get("generation_s")) for r in requests) if v is not None]
        ),
        "inter_chunk_gap": compute_distribution(inter_gap_samples),
        "compression_duration": compute_distribution(
            [v for v in (_non_negative(c.get("duration_s")) for c in compressions) if v is not None]
        ),
        "stall_count": stall_count,
        "stall_threshold_s": stall_threshold,
        "max_inter_chunk_gap_s": max(inter_gap_samples) if inter_gap_samples else None,
        "streaming_output_tok_per_s": streaming_rate,
        "e2e_output_tok_per_s": e2e_rate,
        "compatible_streaming_requests": streaming_count,
        "compatible_e2e_requests": e2e_count,
        "runtime_overhead_s": sum(overhead_samples) if overhead_samples else None,
    }


def _compression_section(
    compressions: Sequence[Mapping[str, Any]], session_row: Mapping[str, Any] | None
) -> dict[str, Any]:
    before = [v for v in (_int_or_none(c.get("tokens_before")) for c in compressions) if v is not None]
    after = [v for v in (_int_or_none(c.get("tokens_after")) for c in compressions) if v is not None]
    reclaimed = [v for v in (_int_or_none(c.get("tokens_reclaimed")) for c in compressions) if v is not None]
    events = []
    for compression in compressions:
        events.append(
            {
                "attempt_id": _text(compression.get("attempt_id")),
                "trigger_source": _text(compression.get("trigger_source")),
                "method": _text(compression.get("method")),
                "status": _text(compression.get("status")) or "unknown",
                "started_at_utc": utc_iso(_finite(compression.get("started_at_utc"))),
                "duration_s": _non_negative(compression.get("duration_s")),
                "tokens_before": _int_or_none(compression.get("tokens_before")),
                "tokens_after": _int_or_none(compression.get("tokens_after")),
                "tokens_reclaimed": _int_or_none(compression.get("tokens_reclaimed")),
                "fallback_used": bool(compression.get("fallback_used")),
            }
        )
    fallback_streak = _int_or_zero((session_row or {}).get("compression_fallback_streak"))
    ineffective = _int_or_zero((session_row or {}).get("compression_ineffective_count"))
    overload = _int_or_zero((session_row or {}).get("compression_overload_streak"))
    return {
        "count": len(compressions),
        "fallback_streak": fallback_streak,
        "ineffective_count": ineffective,
        "overload_streak": overload,
        "tokens_before_total": sum(before) if before else None,
        "tokens_after_total": sum(after) if after else None,
        "tokens_reclaimed_total": sum(reclaimed) if reclaimed else None,
        "duration": compute_distribution(
            [v for v in (_non_negative(c.get("duration_s")) for c in compressions) if v is not None]
        ),
        "events": events,
    }


def _context_section(agent: Any, requests: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    compressor = getattr(agent, "context_compressor", None) if agent is not None else None
    used = _int_or_none(getattr(compressor, "last_prompt_tokens", None)) if compressor is not None else None
    length = _int_or_none(getattr(compressor, "context_length", None)) if compressor is not None else None
    if used is None and requests:
        last = requests[-1]
        prompt = sum(
            _int_or_zero(last.get(key))
            for key in ("uncached_input_tokens", "cache_read_tokens", "cache_write_tokens")
        )
        used = prompt or None
    if length is not None and length <= 0:
        length = None
    occupancy = (used / length * 100.0) if (used is not None and length) else None
    remaining = max(0, length - used) if (used is not None and length is not None) else None
    return {
        "used_tokens": used,
        "context_length": length,
        "occupancy_pct": occupancy,
        "remaining_tokens": remaining,
    }


def _tools_section(
    tools: Sequence[Mapping[str, Any]],
    session_row: Mapping[str, Any] | None,
) -> dict[str, Any]:
    intervals: list[tuple[float, float]] = []
    latencies: list[float] = []
    by_name: dict[str, dict[str, Any]] = {}
    failures = 0
    for tool in tools:
        name = _text(tool.get("tool_name")) or "unknown"
        duration = _non_negative(tool.get("duration_s"))
        status = _text(tool.get("status")) or "ok"
        is_error = bool(tool.get("is_error")) or status == "error"
        entry = by_name.setdefault(
            name,
            {"tool_name": name, "calls": 0, "measured_calls": 0, "failures": 0, "latencies": []},
        )
        entry["calls"] += 1
        if is_error:
            entry["failures"] += 1
            failures += 1
        if duration is not None:
            start = _finite(tool.get("start_mono"))
            end = _finite(tool.get("end_mono"))
            if start is None or end is None or end < start:
                start, end = 0.0, duration
            intervals.append((start, end))
            latencies.append(duration)
            entry["measured_calls"] += 1
            entry["latencies"].append(duration)

    measured = len(intervals)
    db_tool_calls = _int_or_zero((session_row or {}).get("tool_call_count"))
    # Dedupe against every live record, not only the timed ones: an untimed call is still
    # present in ``tools`` and is already counted in ``db_tool_calls``.
    historical_unmeasured = max(0, db_tool_calls - len(tools)) if tools else max(0, db_tool_calls)
    total_calls = len(tools) + historical_unmeasured if tools else historical_unmeasured
    wall = union_duration(intervals) if measured else None
    aggregate = aggregate_duration(intervals) if measured else None
    peak = peak_concurrency(intervals) if measured else None
    factor = concurrency_factor(aggregate, wall) if (aggregate is not None and wall) else None

    by_tool: list[dict[str, Any]] = []
    for entry in by_name.values():
        calls = entry["calls"]
        by_tool.append(
            {
                "tool_name": entry["tool_name"],
                "calls": calls,
                "measured_calls": entry["measured_calls"],
                "failures": entry["failures"],
                "failure_rate": (entry["failures"] / calls) if calls else None,
                "aggregate_time_s": sum(entry["latencies"]) if entry["latencies"] else None,
                "latency": compute_distribution(entry["latencies"]),
            }
        )
    by_tool.sort(
        key=lambda item: (
            -(item["aggregate_time_s"] if item["aggregate_time_s"] is not None else -1.0),
            -item["calls"],
            item["tool_name"],
        )
    )
    return {
        "total_calls": total_calls,
        "measured_calls": measured,
        "historical_unmeasured_calls": historical_unmeasured,
        "total_failures": failures,
        "wall_time_s": wall,
        "aggregate_time_s": aggregate,
        "peak_concurrency": peak,
        "concurrency_factor": factor,
        "latency": compute_distribution(latencies),
        "by_tool": by_tool,
    }


def _models_section(
    account_rows: Sequence[Mapping[str, Any]],
    requests: Sequence[Mapping[str, Any]],
    pricing_version: str | None,
    cost_source: str | None,
) -> dict[str, Any]:
    groups: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for row in account_rows:
        role = str(row.get("_role") or "direct")
        if role not in _ROLE_ORDER:
            role = "direct"
        model = normalize_model(row.get("model")) or "unknown"
        provider = normalize_provider(row.get("billing_provider")) or "unknown"
        task = str(row.get("task") or "").strip()
        billing_mode = normalize_billing_mode(row.get("billing_mode"))
        key = (role, provider, model, task, billing_mode)
        group = groups.setdefault(key, {"rows": [], "requests": []})
        group["rows"].append(row)

    request_groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for request in requests:
        if request.get("_historical"):
            continue
        role = str(request.get("role") or "direct")
        if role == "fallback":
            role = "direct"
        model = normalize_model(request.get("model")) or "unknown"
        provider = normalize_provider(request.get("provider")) or "unknown"
        task = str(request.get("task") or "").strip()
        request_groups.setdefault((role, provider, model, task), []).append(request)

    out: list[dict[str, Any]] = []
    for (role, provider, model, task, billing_mode), group in groups.items():
        rows = group["rows"]
        bucket = _bucket_from_rows(rows)
        cost_agg = _cost_for_rows(rows)
        cost = cost_agg.to_dict()
        cost["source"] = cost_agg.source or cost_source
        related = [
            r
            for r in request_groups.get((role, provider, model, task), [])
            if normalize_billing_mode(r.get("billing_mode")) == billing_mode
            or not r.get("billing_mode")
        ]
        streaming_rate, _ = _throughput(related, "generation_s", streaming_only=True)
        out.append(
            {
                "model": model,
                "provider": provider,
                "role": role,
                "task": task,
                "billing_mode": billing_mode,
                "api_calls": bucket["api_calls"],
                "tokens": bucket,
                "cost": cost,
                "request_latency": compute_distribution(
                    [v for v in (_non_negative(r.get("latency_s")) for r in related) if v is not None]
                ),
                "ttfc": compute_distribution(
                    [
                        v
                        for v in (
                            _non_negative(r.get("ttfc_s")) for r in related if r.get("streaming")
                        )
                        if v is not None
                    ]
                ),
                "ttft": compute_distribution(
                    [v for v in (_non_negative(r.get("ttft_s")) for r in related) if v is not None]
                ),
                "streaming_output_tok_per_s": streaming_rate,
            }
        )
    out.sort(key=lambda item: (_ROLE_ORDER.get(item["role"], 9), item["provider"], item["model"], item["task"]))
    return {"by_model_role": out}


def _child_outcome_counts(children: Sequence[Mapping[str, Any]], db_children: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    outcomes = {
        "completed": 0, "running": 0, "failed": 0, "timeout": 0, "interrupted": 0,
        "error": 0, "truncated": 0,
    }
    seen: set[str] = set()
    for child in list(children) + list(db_children):
        ident = str(child.get("child_session_id") or child.get("subagent_id") or "")
        if ident and ident in seen:
            continue
        if ident:
            seen.add(ident)
        status = str(child.get("status") or "unknown")
        if status == "error":
            outcomes["error"] += 1
        elif status in ("timeout", "timed_out"):
            outcomes["timeout"] += 1
        elif status in outcomes:
            outcomes[status] += 1
        elif status == "cancelled":
            outcomes["interrupted"] += 1
        else:
            outcomes["failed"] += 1
        if child.get("truncated") or str(child.get("exit_reason") or "") == "max_iterations":
            outcomes["truncated"] += 1
    return outcomes


#: Coordinator pre-delegation pressure thresholds (see ``orchestration_warnings``).
PROLONGED_FIRST_DELEGATION_S = 120.0
PROLONGED_FIRST_DELEGATION_TURN_S = 60.0
HIGH_PRE_DELEGATION_API_CALLS = 10


def _children_section(
    telemetry_children: Sequence[Mapping[str, Any]],
    db_workers: Sequence[Mapping[str, Any]],
    delegated_bucket: Mapping[str, Any],
    delegated_cost: Mapping[str, Any],
    coordinator_bucket: Mapping[str, Any],
    coordinator_cost: Mapping[str, Any],
    first_delegation: Mapping[str, Any] | None,
) -> dict[str, Any]:
    seen_children: set[str] = set()
    merged: list[Mapping[str, Any]] = []
    for entry in list(telemetry_children) + list(db_workers):
        key = str(entry.get("child_session_id") or entry.get("subagent_id") or "")
        if key and key in seen_children:
            continue
        if key:
            seen_children.add(key)
        merged.append(entry)

    all_children = merged
    intervals: list[tuple[float, float]] = []
    for index, child in enumerate(all_children):
        dispatched = _finite(child.get("_raw_dispatched_utc"))
        started = _finite(child.get("_raw_started_utc"))
        ended = _finite(child.get("_raw_ended_utc"))
        duration = _non_negative(child.get("duration_s"))
        begin = started if started is not None else dispatched
        if begin is None:
            continue
        finish = ended
        if finish is None and duration:
            finish = begin + duration
        if finish is None:
            continue
        intervals.append((begin, max(begin, finish)))

    aggregate = aggregate_duration(intervals) if intervals else None
    wall = union_duration(intervals) if intervals else None
    peak = peak_concurrency(intervals) if intervals else None
    effective = concurrency_factor(aggregate, wall) if (aggregate is not None and wall) else None

    queue_samples = [v for v in (_non_negative(c.get("queue_wait_s")) for c in all_children) if v is not None]
    startup_samples = [
        v for v in (_non_negative(c.get("startup_overhead_s")) for c in all_children) if v is not None
    ]
    duration_samples = [v for v in (_non_negative(c.get("duration_s")) for c in all_children) if v is not None]

    outcomes = _child_outcome_counts(all_children, ())

    time_to_first = _non_negative((first_delegation or {}).get("time_to_first_delegation_s"))
    turn_to_first = _non_negative((first_delegation or {}).get("turn_to_first_delegation_s"))
    pre_calls = _int_or_zero((first_delegation or {}).get("pre_delegation_api_calls"))

    warnings: list[str] = []
    total = sum(
        outcomes[key]
        for key in ("completed", "running", "failed", "timeout", "interrupted", "error")
    )
    failureish = outcomes["failed"] + outcomes["timeout"] + outcomes["error"]
    if total and failureish / total >= 0.5:
        warnings.append(f"high child failure rate: {failureish}/{total} children failed or timed out")
    truncated = outcomes["truncated"]
    if truncated:
        warnings.append(
            f"{truncated} of {total} children hit max_iterations before finishing "
            "(results may be incomplete)"
        )
    measured_overhead = sum(queue_samples) + sum(startup_samples)
    measured_duration = sum(duration_samples)
    if measured_duration > 0 and measured_overhead / measured_duration > 0.4:
        warnings.append(
            "startup+queue overhead exceeds 40% of child runtime "
            f"({measured_overhead:.1f}s of {measured_duration:.1f}s)"
        )
    if len(all_children) >= 2 and peak is not None and peak <= 1 and wall and aggregate:
        warnings.append(
            f"serial multi-child bottleneck: {len(all_children)} children ran one at a time "
            f"(aggregate {aggregate:.1f}s vs wall {wall:.1f}s)"
        )
    if total or time_to_first is not None or turn_to_first is not None:
        slow_dispatch = time_to_first is not None and time_to_first > PROLONGED_FIRST_DELEGATION_S
        slow_turn = turn_to_first is not None and turn_to_first > PROLONGED_FIRST_DELEGATION_TURN_S
        many_calls = pre_calls >= HIGH_PRE_DELEGATION_API_CALLS
        if slow_dispatch or slow_turn or many_calls:
            detail_parts = []
            if time_to_first is not None:
                detail_parts.append(f"{time_to_first:.1f}s after session start")
            if turn_to_first is not None:
                detail_parts.append(f"{turn_to_first:.1f}s into the turn")
            if pre_calls:
                detail_parts.append(f"{pre_calls} coordinator API calls")
            detail = ", ".join(detail_parts) or "no dispatch timing"
            warnings.append(f"late first delegation: {detail} before the first child was dispatched")

    share = None
    delegated_total = _int_or_none(delegated_bucket.get("total_tokens"))
    coordinator_total = _int_or_none(coordinator_bucket.get("total_tokens"))
    if delegated_total is not None:
        # An unmeasured coordinator contributes zero TOKENS (not an unknown share): the share
        # then describes the measured token mix, e.g. 100% when only children reported usage.
        combined = delegated_total + (coordinator_total or 0)
        if combined > 0:
            share = delegated_total / combined

    workers: list[dict[str, Any]] = []
    for child in all_children:
        workers.append({k: v for k, v in child.items() if not k.startswith("_")})
    workers.sort(key=lambda w: (str(w.get("started_at_utc") or ""), str(w.get("subagent_id") or "")))

    return {
        "total_children": max(total, len(all_children)),
        "outcomes": outcomes,
        "aggregate_execution_s": aggregate,
        "wall_time_s": wall,
        "peak_concurrency": peak,
        "effective_parallelism": effective,
        "queue_wait": compute_distribution(queue_samples),
        "startup_overhead": compute_distribution(startup_samples),
        "task_duration": compute_distribution(duration_samples),
        "time_to_first_delegation_s": time_to_first,
        "turn_to_first_delegation_s": turn_to_first,
        "coordinator_vs_delegated": {
            "coordinator_api_calls": _int_or_zero(coordinator_bucket.get("api_calls")),
            "delegated_api_calls": _int_or_zero(delegated_bucket.get("api_calls")),
            "coordinator_tokens": dict(coordinator_bucket),
            "delegated_tokens": dict(delegated_bucket),
            "delegated_token_share": share,
            "coordinator_cost": dict(coordinator_cost),
            "delegated_cost": dict(delegated_cost),
        },
        "orchestration_warnings": warnings,
        "workers": workers,
    }


def _debug_section(
    requests: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    turns: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    clean_events = []
    for event in events:
        message = _sanitize(event.get("message")) or ""
        clean_events.append(
            {
                "timestamp_utc": utc_iso(_finite(event.get("timestamp_utc"))),
                "kind": _text(event.get("kind")) or "error",
                "turn_id": _text(event.get("turn_id")),
                "request_id": _text(event.get("request_id")),
                "model": normalize_model(event.get("model")),
                "provider": normalize_provider(event.get("provider")),
                "attempt": _int_or_none(event.get("attempt")),
                "http_status": _int_or_none(event.get("http_status")),
                "duration_s": _non_negative(event.get("duration_s")),
                "reason": _sanitize(event.get("reason"), max_chars=120),
                "message": message[:500],
            }
        )
    kinds = [str(e.get("kind") or "") for e in clean_events]
    if clean_events:
        summary = {
            "requests": len(requests),
            "retries": kinds.count("retry"),
            "reconnects": kinds.count("reconnect"),
            "stalls": kinds.count("stall"),
            "timeouts": kinds.count("timeout"),
            "cancellations": kinds.count("cancellation"),
            "errors": kinds.count("error"),
            "partial_streams": kinds.count("partial_stream"),
        }
    else:
        summary = {
            "requests": len(requests),
            "retries": sum(max(0, _int_or_zero(r.get("attempt")) - 1) for r in requests)
            + sum(_int_or_zero(t.get("retries")) for t in turns),
            "reconnects": sum(_int_or_zero(t.get("reconnects")) for t in turns),
            "stalls": sum(_int_or_zero(r.get("stall_count")) for r in requests)
            + sum(_int_or_zero(t.get("stalls")) for t in turns),
            "timeouts": sum(1 for r in requests if r.get("status") == "timed_out"),
            "cancellations": sum(1 for r in requests if r.get("status") == "interrupted"),
            "errors": sum(1 for r in requests if r.get("status") == "error"),
            "partial_streams": sum(1 for r in requests if r.get("status") == "partial_stream"),
        }
    request_views = []
    for request in requests:
        view = {k: v for k, v in request.items() if not k.startswith("_")}
        if view.get("error"):
            view["error"] = str(_sanitize(view["error"]) or "")[:500]
        request_views.append(view)
    return {"summary": summary, "requests": request_views, "events": clean_events}


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def collect_session_stats(
    session_id: str | None,
    *,
    agent: Any = None,
    session_db: Any = None,
    db_path: str | Path | None = None,
    cli: Any = None,
    now_utc: float | None = None,
    now_mono: float | None = None,
) -> dict[str, Any]:
    """Collect a deterministic, JSON-serializable stats payload for one session.

    ``session_id`` falls back to ``agent.session_id``.  *cli* is accepted for call-site
    symmetry and is not otherwise consulted.
    """
    del cli  # reserved for the CLI surface; the collector reads agent/session_db only.
    now_utc = _finite(now_utc)
    if now_utc is None:
        now_utc = time.time()
    now_mono = _finite(now_mono)

    sid = _text(session_id) or _text(getattr(agent, "session_id", None))

    snapshot = _telemetry_snapshot(agent, now_mono, now_utc)
    turns = [_turn_view(t) for t in _records(snapshot, "turns")]
    requests = [_request_view(r) for r in _records(snapshot, "requests")]
    active_turn = snapshot.get("active_turn")
    if isinstance(active_turn, Mapping):
        active_view = _turn_view(active_turn)
        active_id = active_view.get("turn_id")
        if not active_id or not any(t.get("turn_id") == active_id for t in turns):
            turns.append({**active_view, "_active": True})
    tools = _records(snapshot, "tools")
    compressions = _records(snapshot, "compressions")
    telemetry_children = [
        _child_view(child, index) for index, child in enumerate(_records(snapshot, "children"))
    ]
    events = _records(snapshot, "debug_events")

    db: _Db | None = None
    conn: sqlite3.Connection | None = None
    path = _resolve_db_path(db_path, session_db, agent)
    try:
        if path is not None:
            conn = _open_readonly(path)
            if conn is not None:
                db = _Db(conn)
    except Exception:
        db = None

    session_row: dict[str, Any] | None = None
    own_ids: list[str] = []
    delegated_ids: list[str] = []
    try:
        if db is not None and sid:
            session_row = db.session(sid)
            own_ids = _own_lineage(db, sid)
            delegated_ids = _delegated_descendants(db, own_ids)
    except Exception:
        session_row = session_row or None
        own_ids = own_ids or ([sid] if sid else [])
        delegated_ids = delegated_ids or []

    if not own_ids and sid:
        own_ids = [sid]
    own_set = set(own_ids)
    delegated_set = set(delegated_ids)

    if session_row is None and own_ids and db is not None:
        session_row = db.session(own_ids[-1])

    user_message_times: list[float] = []
    if db is not None and own_ids:
        user_message_times = _user_message_timestamps(db, own_ids)
    if session_row is not None:
        session_row = dict(session_row)
        session_row.setdefault(
            "_user_message_count",
            len(user_message_times) if user_message_times else _int_or_zero(session_row.get("message_count")),
        )

    # -- usage rows ---------------------------------------------------------
    persisted_rows: list[dict[str, Any]] = []
    if db is not None and (own_ids or delegated_ids):
        all_ids = list(dict.fromkeys(own_ids + delegated_ids))
        if db.has_table("session_model_usage"):
            persisted_rows = _model_usage_rows(db, all_ids)
            if not persisted_rows and db.has_table("sessions"):
                # An empty/legacy per-model table (created by a migration but never populated)
                # leaves the sessions aggregate as the only persisted truth.
                persisted_rows = _session_aggregate_rows(db, all_ids, own_ids)
        elif db.has_table("sessions"):
            persisted_rows = _session_aggregate_rows(db, all_ids, own_ids)
        for row in persisted_rows:
            row["_role"] = _row_role(row, own_set, delegated_set)

    store = session_db if session_db is not None else getattr(agent, "_session_db", None)
    pending_rows, queue_readable = _pending_rows(store, own_set, delegated_set)
    for row in pending_rows:
        row["_role"] = _row_role(row, own_set, delegated_set)
        if row["_role"] is None:
            row["_role"] = "direct"

    live_rows = _live_request_rows(requests)
    counter_row = _counter_row(agent)
    if not live_rows and counter_row is not None:
        live_rows = [counter_row]
    live_rows = [row for row in live_rows if row.get("_role") in _ROLE_ORDER]

    def partition(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
        buckets: dict[str, list[Mapping[str, Any]]] = {"direct": [], "auxiliary": [], "delegated": []}
        for row in rows:
            role = str(row.get("_role") or "direct")
            if role not in buckets:
                role = "direct"
            buckets[role].append(row)
        return buckets

    persisted = partition(persisted_rows)
    pending = partition(pending_rows)
    live = partition(live_rows)

    totals: dict[str, dict[str, Any]] = {}
    live_additive: dict[str, list[Mapping[str, Any]]] = {role: [] for role in _ROLE_ORDER}
    residual_buckets: dict[str, dict[str, Any]] = {}
    for role in ("direct", "auxiliary", "delegated"):
        persisted_bucket = _bucket_from_rows(persisted[role])
        pending_bucket = _bucket_from_rows(pending[role])
        live_bucket = _bucket_from_rows(live[role])
        if queue_readable:
            totals[role] = _reconcile_bucket(
                persisted_bucket, pending_bucket, live_bucket, queue_readable=True
            )
            continue
        base = _add_buckets(persisted_bucket, pending_bucket)
        if not _bucket_has_usage(base):
            # Nothing persisted (or only default-zero aggregate columns) for this role: every
            # live fact is genuinely new.
            live_additive[role] = list(live[role])
            totals[role] = _add_buckets(base, live_bucket)
            continue
        role_ids = list(own_ids) if role in ("direct", "auxiliary") else list(delegated_ids)
        watermark = _scope_watermark(db, role_ids, direct_only=(role == "direct"))
        newer, untimestamped = _post_watermark_rows(live[role], watermark)
        if watermark is None:
            # No flush stamp exists (legacy DB): add only the live surplus over the persisted
            # totals instead of blindly summing both copies of the same calls.
            residual = _residual_bucket(live_bucket, persisted_bucket)
            live_additive[role] = []
        else:
            residual = _residual_bucket(_bucket_from_rows(untimestamped), persisted_bucket)
            live_additive[role] = list(newer)
        residual_buckets[role] = residual
        totals[role] = _add_buckets(
            base, _add_buckets(_bucket_from_rows(newer), residual)
        )

    direct = totals["direct"]
    auxiliary = totals["auxiliary"]
    delegated = totals["delegated"]

    # ``api_calls`` counts request ATTEMPTS, not just attempts that returned usage: retried,
    # cancelled, and interrupted requests still consumed a direct API call.  Trust the largest
    # independently observed count so a partial live ring cannot under-report a turn's calls.
    attempts = _direct_api_attempts(turns, requests, persisted["direct"] + pending["direct"], totals)
    if attempts > _int_or_zero(direct.get("api_calls")):
        direct = _bucket_with_api_calls(direct, attempts)
        totals["direct"] = direct

    # Account rows used for per-model attribution must match the reconciled totals.
    account_rows: list[Any] = []
    account_rows.extend(persisted_rows)
    account_rows.extend(pending_rows)
    if queue_readable:
        for role in ("direct", "auxiliary", "delegated"):
            row_sum = _bucket_from_rows([r for r in persisted[role] + pending[role]])
            residual = {
                key: max(0, _int_or_zero(totals[role].get(key)) - _int_or_zero(row_sum.get(key)))
                for key in ("uncached_input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
            }
            residual_calls = max(0, _int_or_zero(totals[role].get("api_calls")) - _int_or_zero(row_sum.get("api_calls")))
            if any(residual.values()) or residual_calls:
                account_rows.append(
                    {
                        "session_id": sid,
                        "model": getattr(agent, "model", None),
                        "billing_provider": getattr(agent, "provider", None),
                        "billing_mode": getattr(agent, "billing_mode", None),
                        "task": "",
                        "api_call_count": residual_calls,
                        "input_tokens": residual["uncached_input_tokens"],
                        "output_tokens": residual["output_tokens"],
                        "cache_read_tokens": residual["cache_read_tokens"],
                        "cache_write_tokens": residual["cache_write_tokens"],
                        "reasoning_tokens": None,
                        "estimated_cost_usd": None,
                        "actual_cost_usd": None,
                        "cost_status": None,
                        "cost_source": None,
                        "_role": role,
                    }
                )
    else:
        for role in ("direct", "auxiliary", "delegated"):
            account_rows.extend(live_additive[role])
            residual_row = _residual_row(
                residual_buckets.get(role) or build_token_bucket(available=False),
                role=role,
                session_id=sid,
                agent=agent,
            )
            if residual_row is not None:
                account_rows.append(residual_row)
    if queue_readable and not persisted_rows and not pending_rows:
        # Nothing can have been flushed yet (no store rows at all): live is the only source.
        account_rows.extend(live_rows)

    for row in account_rows:
        if not row.get("_role"):
            row["_role"] = _row_role(row, own_set, delegated_set) or "direct"

    # -- in-memory children -------------------------------------------------
    # A child finished after its telemetry was recorded may not be in state.db yet (or there is
    # no DB at all, e.g. an in-memory session).  Fold the not-yet-persisted share of each live
    # child into ``tokens.delegated`` so delegation spend is never silently dropped.
    child_rows = _in_memory_child_rows(telemetry_children, account_rows)
    if child_rows:
        delegated = _add_buckets(delegated, _bucket_from_rows(child_rows))
        totals["delegated"] = delegated
        account_rows.extend(child_rows)

    inclusive = sum_token_buckets([direct, auxiliary, delegated])

    cost_direct = _cost_for_rows([r for r in account_rows if r.get("_role") == "direct"])
    cost_auxiliary = _cost_for_rows([r for r in account_rows if r.get("_role") == "auxiliary"])
    cost_delegated = _cost_for_rows([r for r in account_rows if r.get("_role") == "delegated"])

    # A fresh in-memory session has no cost rows; the agent's live estimate is the truth.
    agent_cost_status = (_text(getattr(agent, "session_cost_status", None)) or "").lower()
    agent_estimated_cost = _non_negative(getattr(agent, "session_estimated_cost_usd", None))
    if cost_direct.status == "unknown" and agent_estimated_cost not in (None, 0.0):
        cost_direct.add_row(
            {
                "estimated_cost_usd": agent_estimated_cost,
                "actual_cost_usd": None,
                "cost_status": agent_cost_status or "estimated",
                "cost_source": getattr(agent, "session_cost_source", None),
                "billing_mode": None,
            }
        )

    cost_inclusive = _merge_cost_aggs([cost_direct, cost_auxiliary, cost_delegated])

    by_aux_task: dict[str, list[Mapping[str, Any]]] = {}
    aux_rows = [r for r in account_rows if r.get("_role") == "auxiliary"]
    for row in aux_rows:
        task = str(row.get("task") or "").strip() or "unknown"
        by_aux_task.setdefault(task, []).append(row)
    by_aux_task_buckets = {task: _bucket_from_rows(rows) for task, rows in sorted(by_aux_task.items())}

    # -- children -----------------------------------------------------------
    delegated_cost_dict = cost_delegated.to_dict()
    coordinator_cost = _merge_cost_aggs([cost_direct, cost_auxiliary]).to_dict()
    coordinator_bucket = sum_token_buckets([direct, auxiliary])

    db_workers: list[dict[str, Any]] = []
    if db is not None and delegated_ids:
        for child_id in delegated_ids:
            row = db.session(child_id)
            if not row:
                continue
            # A delegated child's compression continuation is part of the same worker; its
            # tokens are already in the delegated bucket, so do not list it as a second child.
            parent_row = db.session(str(row.get("parent_session_id") or ""))
            if parent_row is not None and str(row.get("parent_session_id") or "") in delegated_set:
                if parent_row.get("end_reason") == "compression" and not _is_usage_boundary(row):
                    continue
            child_rows = [r for r in persisted_rows if str(r.get("session_id") or "") == child_id]
            child_bucket = _bucket_from_rows(child_rows)
            child_cost = _cost_for_rows(child_rows).to_dict()
            started_epoch = _finite(row.get("started_at"))
            ended_epoch = _finite(row.get("ended_at"))
            db_workers.append(
                {
                    "subagent_id": str(_model_config(row).get("_subagent_id") or "") or None,
                    "child_session_id": child_id,
                    "parent_session_id": _text(row.get("parent_session_id")),
                    "batch_id": None,
                    "task_index": None,
                    "role": "",
                    "depth": 1,
                    "model": normalize_model(row.get("model")),
                    "provider": normalize_provider(row.get("billing_provider")),
                    "status": "completed" if row.get("ended_at") else "running",
                    "exit_reason": _text(row.get("end_reason")),
                    "truncated": _text(row.get("end_reason")) == "max_iterations",
                    "started_at_utc": utc_iso(started_epoch),
                    "ended_at_utc": utc_iso(ended_epoch),
                    "duration_s": (
                        max(0.0, ended_epoch - started_epoch)
                        if ended_epoch is not None and started_epoch is not None
                        else None
                    ),
                    "queue_wait_s": None,
                    "startup_overhead_s": None,
                    "api_calls": _int_or_zero(row.get("api_call_count")),
                    "tool_calls": _int_or_zero(row.get("tool_call_count")),
                    "tokens": child_bucket,
                    "estimated_cost_usd": child_cost["estimated_usd"],
                    "actual_cost_usd": child_cost["actual_usd"],
                    "cost_status": child_cost["status"],
                    "error": None,
                    "_raw_started_utc": started_epoch,
                    "_raw_ended_utc": ended_epoch,
                }
            )

    # ``async_delegations`` supplies dispatch/queue facts when the delegated child sessions
    # themselves are absent from ``sessions`` (older stores); otherwise those session rows are
    # the worker list and async rows would duplicate it.
    if not delegated_ids:
        db_workers = _merge_async_delegations(db, db_workers, sid, delegated_ids)

    first_delegation = _first_delegation_facts(
        snapshot=snapshot,
        session_row=session_row,
        turns=turns,
        telemetry_children=telemetry_children,
        requests=requests,
        db_dispatch=_first_async_dispatch(db, sid),
        user_message_times=user_message_times,
    )

    children_section = _children_section(
        telemetry_children,
        db_workers,
        delegated,
        delegated_cost_dict,
        coordinator_bucket,
        coordinator_cost,
        first_delegation,
    )

    # -- tools / session / timings -----------------------------------------
    tools_section = _tools_section(tools, session_row)
    legacy_historical = bool(
        (db is not None and (persisted_rows or session_row is not None))
        and not turns
        and not requests
        and not tools
    )
    session_section = _session_section(
        session_id=sid,
        agent=agent,
        snapshot=snapshot,
        session_row=session_row,
        turns=turns,
        requests=requests,
        children=list(telemetry_children) + list(db_workers),
        tools_total=tools_section["total_calls"],
        inclusive_calls=_int_or_zero(inclusive.get("api_calls")),
        now_utc=now_utc,
        legacy_historical=legacy_historical,
    )

    last_turn = None
    if turns:
        last_turn = {k: v for k, v in turns[-1].items() if not k.startswith("_")}
    elif legacy_historical:
        last_turn = _historical_last_turn(db, own_ids, session_row)

    timings = _timings_section(snapshot, turns, requests, compressions)
    context = _context_section(agent, requests)

    pricing_version = _text((session_row or {}).get("pricing_version"))
    cost_source = _text((session_row or {}).get("cost_source")) or cost_inclusive.source

    models_section = _models_section(account_rows, requests, pricing_version, cost_source)

    tokens_section = {
        "direct": direct,
        "auxiliary": auxiliary,
        "delegated": delegated,
        "inclusive": inclusive,
        "by_aux_task": by_aux_task_buckets,
        "context": context,
        "compression": _compression_section(compressions, session_row),
        "cost": {
            "direct": cost_direct.to_dict(),
            "auxiliary": cost_auxiliary.to_dict(),
            "delegated": delegated_cost_dict,
            "inclusive": cost_inclusive.to_dict(),
            "pricing_version": pricing_version,
            "cost_source": cost_source,
        },
    }

    payload = {
        "schema_version": STATS_SCHEMA_VERSION,
        "generated_at_utc": utc_iso(now_utc),
        "session": session_section,
        "last_turn": last_turn,
        "timings": timings,
        "tokens": tokens_section,
        "tools": tools_section,
        "models": models_section,
        "children": children_section,
        "debug": _debug_section(requests, events, turns),
    }
    payload = _json_safe(payload)
    if conn is not None:
        try:
            conn.close()
        except sqlite3.Error:
            pass
    return payload


def _merge_async_delegations(
    db: _Db | None,
    db_workers: list[dict[str, Any]],
    session_id: str | None,
    delegated_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Attach ``async_delegations`` dispatch/queue facts to DB-derived workers."""
    if db is None or not db.has_table("async_delegations"):
        return db_workers
    columns = db.columns("async_delegations")
    id_column = "origin_session_id" if "origin_session_id" in columns and "origin_session" not in columns else "origin_session"
    if id_column not in columns:
        return db_workers
    where = [f"{id_column} = ?"]
    params: list[Any] = [session_id]
    if "parent_session_id" in columns:
        where.append("parent_session_id = ?")
        params.append(session_id)
        if delegated_ids:
            where.append("parent_session_id IN (" + ",".join("?" * len(delegated_ids)) + ")")
            params.extend(delegated_ids)
    selected = [
        column
        for column in ("delegation_id", "parent_session_id", "state", "dispatched_at", "completed_at", "task_json")
        if column in columns
    ]
    if "delegation_id" not in selected:
        return db_workers
    rows = db.rows(
        f"SELECT {', '.join(selected)} FROM async_delegations WHERE {' OR '.join(where)}", params
    )
    known = {str(worker.get("child_session_id") or "") for worker in db_workers}
    for row in rows:
        task = _parse_json_object(row.get("task_json"))
        state = _text(row.get("state")) or "unknown"
        status = {
            "completed": "completed",
            "failed": "failed",
            "error": "error",
            "timeout": "timeout",
            "timed_out": "timeout",
            "cancelled": "interrupted",
            "running": "running",
            "queued": "running",
            "dispatched": "running",
        }.get(state, state)
        child_id = _text(task.get("session_id"))
        dispatched = _finite(row.get("dispatched_at"))
        completed = _finite(row.get("completed_at"))
        duration = max(0.0, completed - dispatched) if (dispatched is not None and completed is not None) else None
        worker = {
            "subagent_id": _text(row.get("delegation_id")),
            "child_session_id": child_id,
            "parent_session_id": _text(row.get("parent_session_id")),
            "batch_id": None,
            "task_index": _int_or_none(task.get("index")),
            "role": _text(task.get("role")) or "",
            "depth": 1,
            "model": normalize_model(task.get("model")),
            "provider": normalize_provider(task.get("provider")),
            "status": status,
            "exit_reason": _text(task.get("exit_reason")),
            "truncated": bool(task.get("truncated"))
            or _text(task.get("exit_reason")) == "max_iterations",
            "started_at_utc": utc_iso(dispatched),
            "ended_at_utc": utc_iso(completed),
            "duration_s": duration,
            "queue_wait_s": _non_negative(task.get("queue_wait_s")),
            "startup_overhead_s": None,
            "api_calls": _int_or_zero(task.get("api_calls")),
            "tool_calls": _int_or_zero(task.get("tool_calls")),
            "tokens": task.get("tokens") if isinstance(task.get("tokens"), Mapping) else None,
            "estimated_cost_usd": _non_negative(task.get("estimated_cost_usd")),
            "actual_cost_usd": _non_negative(task.get("actual_cost_usd")),
            "cost_status": _text(task.get("cost_status")),
            "error": None,
            "_raw_dispatched_utc": dispatched,
            "_raw_started_utc": _non_negative(task.get("started_at")),
            "_raw_ended_utc": completed,
        }
        if child_id and child_id in known:
            continue
        if child_id:
            known.add(child_id)
        db_workers.append(worker)
    return db_workers
