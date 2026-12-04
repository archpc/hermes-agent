"""Live, thread-safe runtime telemetry recorder for a single agent session.

Implements Section 1 of the shared CLI-stats contract (``hermes.cli_stats.v1``):
a lazily attached ``SessionTelemetry`` that records turn / request / tool /
compression / delegation / debug timing without touching durable storage.

Design rules (non-negotiable):

* Durations use ``time.monotonic()``; UTC timestamps use ``time.time()``.
* Every collection is a bounded ``collections.deque(maxlen=...)`` sized by
  ``MAX_*_RECORDS`` from :mod:`hermes_cli.stats_contract`.
* All mutation happens under one ``threading.RLock`` so ``/stats`` can call
  :meth:`SessionTelemetry.snapshot` mid-stream from the UI thread.
* No synchronous DB writes and no I/O; hooks are fail-open at their call sites.
* LLM requests send CanonicalUsage; nothing raw (prompts, message bodies,
  headers, tool arguments/results) is ever retained. Error/debug strings pass
  through :func:`sanitize_telemetry_text`, which force-redacts secrets.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
import weakref
from collections import deque
from contextlib import suppress
from typing import Any, Deque, Dict, Iterable, Optional, Tuple

from hermes_cli.stats_contract import (
    DEFAULT_STALL_THRESHOLD_S,
    MAX_CHILD_RECORDS,
    MAX_COMPRESSION_RECORDS,
    MAX_DEBUG_EVENTS,
    MAX_REQUEST_RECORDS,
    MAX_TOOL_RECORDS,
    MAX_TURN_RECORDS,
    aggregate_duration,
    build_token_bucket,
    clip_intervals,
    normalize_intervals,
    union_duration,
)

# Per-turn interval rings: a single turn cannot grow without bound even if a
# pathological tool loop issues thousands of calls.
MAX_INTERVALS_PER_TURN = 512
# Inter-chunk gap samples retained per request (contract suggests <= 64).
MAX_INTER_CHUNK_GAPS = 64
# Debug/error strings are truncated after redaction.
MAX_SANITIZED_CHARS = 500

_TURN_STATUSES = frozenset(
    {"running", "completed", "interrupted", "failed", "cancelled", "timed_out"}
)

# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{6,}")
# Auth scheme words that carry their credential as one opaque token (``Basic <base64>``,
# ``Bearer <jwt>``...).  The scheme is consumed with the credential so the base64/JWT body
# cannot survive as an orphan after the header name is masked.
_AUTH_SCHEME_WORD = (
    r"(?:basic|bearer|bot|token|oauth|apikey|api-key|scram-sha-1|scram-sha-256|"
    r"mutual|vapid|hoba)"
)
# Digest/NTLM/Negotiate/AWS SigV4 headers are comma-separated parameter lists rather than a
# single token; mask the whole header value up to the next statement boundary.
_AUTH_PARAM_LIST_SCHEMES = r"(?:digest|negotiate|ntlm|aws4-hmac-sha256)"
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(authorization|proxy-authorization|x-api-key|api-key|api_key)\b"
    r"(\s*[:=]\s*)"
    r"(?:"
    rf"{_AUTH_PARAM_LIST_SCHEMES}\b[^;\n\r]*"
    rf"|(?:{_AUTH_SCHEME_WORD})\b\s*[^\s,;'\"]+"
    r"|[^\s,;'\"]+"
    r")"
)
_URL_USERINFO_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)([^/\s:@]+):([^@\s/]+)@")
_SENSITIVE_QUERY_RE = re.compile(
    r"(?i)([?&](?:access_token|refresh_token|id_token|token|api_key|apikey|key|secret|"
    r"password|passwd|sig|signature|auth|credential)=)[^&\s#]+"
)
_PEM_BLOCK_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)


def sanitize_telemetry_text(
    text: Any, *, max_chars: int = MAX_SANITIZED_CHARS, fallback: str = "[redacted]"
) -> Optional[str]:
    """Return *text* force-redacted, single-line and bounded; ``None`` stays ``None``.

    The redaction is defence-in-depth: :func:`agent.redact.redact_sensitive_text`
    runs first (secrets, bearer/API keys, Authorization headers, URL userinfo and
    credential query params via ``redact_url_credentials``); targeted regexes
    then guarantee the same classes are masked even if the redactor is disabled
    or changes. The result is re-redacted after truncation so a cut cannot split
    a secret into an unmasked prefix.
    """
    if text is None:
        return None
    try:
        value = text if isinstance(text, str) else str(text)
    except Exception:
        return fallback
    if not value:
        return ""
    try:
        from agent.redact import redact_sensitive_text

        value = redact_sensitive_text(value, force=True, redact_url_credentials=True)
    except Exception:
        pass
    with suppress(Exception):
        value = _PEM_BLOCK_RE.sub("[redacted-private-key]", value)
    value = _BEARER_RE.sub("Bearer ***", value)
    value = _AUTH_HEADER_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}***", value)
    value = _URL_USERINFO_RE.sub(lambda m: f"{m.group(1)}***:***@", value)
    value = _SENSITIVE_QUERY_RE.sub(lambda m: f"{m.group(1)}***", value)
    try:
        from agent.redact import redact_log_urls

        value = redact_log_urls(value)
    except Exception:
        pass
    value = " ".join(value.split())
    if len(value) > max_chars:
        value = value[: max(0, max_chars - 3)].rstrip() + "..."
    with suppress(Exception):
        from agent.redact import redact_sensitive_text as _again

        value = _again(value, force=True, redact_url_credentials=True)
    return value


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if f == f and f not in (float("inf"), float("-inf")) else default


def _opt_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _opt_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _new_interval_ring() -> deque[tuple[float, float]]:
    return deque(maxlen=MAX_INTERVALS_PER_TURN)


def _new_token_acc() -> dict[str, Any]:
    return {
        "available": False,
        "api_calls": 0,
        "uncached_input_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
    }


def _token_bucket(acc: dict[str, Any]) -> dict[str, Any]:
    return build_token_bucket(
        api_calls=int(acc.get("api_calls") or 0),
        uncached_input_tokens=acc.get("uncached_input_tokens") or 0,
        cache_read_tokens=acc.get("cache_read_tokens") or 0,
        cache_write_tokens=acc.get("cache_write_tokens") or 0,
        output_tokens=acc.get("output_tokens") or 0,
        reasoning_tokens=acc.get("reasoning_tokens") or 0,
        available=bool(acc.get("available")),
    )


def _add_usage(acc: dict[str, Any], usage: Any) -> None:
    """Fold a CanonicalUsage-like object into an accumulator (never double counts)."""
    if usage is None:
        return
    try:
        acc["uncached_input_tokens"] += int(getattr(usage, "input_tokens", 0) or 0)
        acc["cache_read_tokens"] += int(getattr(usage, "cache_read_tokens", 0) or 0)
        acc["cache_write_tokens"] += int(getattr(usage, "cache_write_tokens", 0) or 0)
        acc["output_tokens"] += int(getattr(usage, "output_tokens", 0) or 0)
        acc["reasoning_tokens"] += int(getattr(usage, "reasoning_tokens", 0) or 0)
        acc["available"] = True
    except Exception:
        pass


def _turn_status(status: Any) -> str:
    value = str(status or "").strip().lower()
    return value if value in _TURN_STATUSES and value != "running" else "completed"


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------


class SessionTelemetry:
    """Bounded, thread-safe in-memory recorder for one agent session."""

    def __init__(
        self,
        *,
        session_id: str = "",
        task_id: str = "",
        stall_threshold_s: float = DEFAULT_STALL_THRESHOLD_S,
        started_mono: Optional[float] = None,
        started_utc: Optional[float] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.session_id = str(session_id or "")
        self.task_id = str(task_id or "")
        self.stall_threshold_s = _finite(stall_threshold_s, DEFAULT_STALL_THRESHOLD_S) or DEFAULT_STALL_THRESHOLD_S
        self._session_started_mono = _finite(started_mono, time.monotonic()) if started_mono is not None else time.monotonic()
        self._session_started_utc = _finite(started_utc, time.time()) if started_utc is not None else time.time()

        self._active_turn: Optional[dict[str, Any]] = None
        self._turns: deque[dict[str, Any]] = deque(maxlen=MAX_TURN_RECORDS)
        self._requests: deque[dict[str, Any]] = deque(maxlen=MAX_REQUEST_RECORDS)
        self._tools: deque[dict[str, Any]] = deque(maxlen=MAX_TOOL_RECORDS)
        self._compressions: deque[dict[str, Any]] = deque(maxlen=MAX_COMPRESSION_RECORDS)
        self._children: deque[dict[str, Any]] = deque(maxlen=MAX_CHILD_RECORDS)
        self._debug_events: deque[dict[str, Any]] = deque(maxlen=MAX_DEBUG_EVENTS)

        self._requests_by_id: dict[str, dict[str, Any]] = {}
        self._tools_by_id: dict[str, dict[str, Any]] = {}
        self._tool_start_mono: dict[str, float] = {}
        self._compressions_by_id: dict[str, dict[str, Any]] = {}
        self._open_compression: Optional[dict[str, Any]] = None
        self._children_by_subagent: dict[str, dict[str, Any]] = {}

        self._first_turn_start_mono: Optional[float] = None
        self._first_delegation_mono: Optional[float] = None
        # A subagent's recorder points at its parent's recorder so the first LLM
        # call can stamp the parent's child-startup overhead without a back-channel.
        self._parent_tel: Optional[SessionTelemetry] = None
        self._parent_subagent_id: Optional[str] = None

    def link_parent(self, parent: SessionTelemetry, subagent_id: str) -> None:
        """Bind this (child) recorder to a parent recorder for delegation timing."""
        if not isinstance(parent, SessionTelemetry) or not subagent_id:
            return
        with self._lock:
            self._parent_tel = parent
            self._parent_subagent_id = str(subagent_id)

    # -- introspection -----------------------------------------------------

    @property
    def active_turn_id(self) -> Optional[str]:
        with self._lock:
            turn = self._active_turn
            return turn.get("turn_id") if isinstance(turn, dict) else None

    @property
    def session_started_mono(self) -> float:
        return self._session_started_mono

    def first_request_start_mono(self) -> Optional[float]:
        """Monotonic start of the session's first recorded provider request."""
        with self._lock:
            for rec in self._requests:
                start = _opt_float(rec.get("start_mono"))
                if start is not None:
                    return start
        return None

    # -- turn lifecycle ----------------------------------------------------

    def start_turn(
        self,
        *,
        task_id: str = "",
        session_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        start_mono: Optional[float] = None,
        started_utc: Optional[float] = None,
    ) -> str:
        """Open a turn and return its id; an unfinished prior turn is closed honestly."""
        now_mono = _finite(start_mono, time.monotonic()) if start_mono is not None else time.monotonic()
        now_utc = _finite(started_utc, time.time()) if started_utc is not None else time.time()
        with self._lock:
            if self._active_turn is not None:
                self._finish_turn_locked(
                    status="interrupted", exit_reason="superseded", end_mono=now_mono, error=None
                )
            turn_id = str(turn_id or uuid.uuid4().hex)
            turn: dict[str, Any] = {
                "turn_id": turn_id,
                "task_id": str(task_id or ""),
                "session_id": str(session_id if session_id is not None else self.session_id),
                "status": "running",
                "exit_reason": None,
                "started_at_utc": now_utc,
                "ended_at_utc": None,
                "start_mono": now_mono,
                "end_mono": None,
                "llm_intervals": _new_interval_ring(),
                "tool_intervals": _new_interval_ring(),
                "compression_intervals": _new_interval_ring(),
                "delegation_intervals": _new_interval_ring(),
                "backoff_intervals": _new_interval_ring(),
                "api_calls": 0,
                "retries": 0,
                "reconnects": 0,
                "stalls": 0,
                "tool_calls": 0,
                "tool_failures": 0,
                "ttfc_s": None,
                "ttft_s": None,
                "generation_s": 0.0,
                "generation_seen": False,
                "stream_output_tokens": 0,
                "stream_generation_s": 0.0,
                "tokens": _new_token_acc(),
                "error": None,
            }
            self._active_turn = turn
            if self._first_turn_start_mono is None:
                self._first_turn_start_mono = now_mono
            return turn_id

    def finish_turn(
        self,
        *,
        turn_id: Optional[str] = None,
        status: str = "completed",
        exit_reason: Optional[str] = None,
        error: Any = None,
        end_mono: Optional[float] = None,
        ended_utc: Optional[float] = None,
    ) -> None:
        with self._lock:
            turn = self._active_turn
            if turn is None:
                return
            if turn_id and turn.get("turn_id") != str(turn_id):
                # A stale finish for an earlier turn must not close the current one.
                return
            self._finish_turn_locked(
                status=status,
                exit_reason=exit_reason,
                end_mono=(_finite(end_mono, time.monotonic()) if end_mono is not None else time.monotonic()),
                error=error,
                ended_utc=(_finite(ended_utc, time.time()) if ended_utc is not None else time.time()),
            )

    def _finish_turn_locked(
        self,
        *,
        status: str,
        exit_reason: Optional[str],
        end_mono: float,
        error: Any,
        ended_utc: Optional[float] = None,
    ) -> None:
        turn = self._active_turn
        if turn is None:
            return
        start = _finite(turn.get("start_mono"), end_mono)
        turn["status"] = _turn_status(status)
        turn["exit_reason"] = (str(exit_reason) if exit_reason else None)
        turn["end_mono"] = max(start, end_mono)
        turn["ended_at_utc"] = ended_utc if ended_utc is not None else time.time()
        turn["error"] = sanitize_telemetry_text(error) if error else None
        self._active_turn = None
        self._turns.append(turn)

    # -- request lifecycle -------------------------------------------------

    def begin_request(
        self,
        *,
        request_id: Optional[str] = None,
        role: str = "direct",
        task: str = "",
        model: str = "",
        provider: str = "",
        api_mode: str = "",
        streaming: bool = False,
        attempt: int = 1,
        start_mono: Optional[float] = None,
        started_utc: Optional[float] = None,
    ) -> str:
        """Open a provider request record and return its id."""
        now_mono = _finite(start_mono, time.monotonic()) if start_mono is not None else time.monotonic()
        now_utc = _finite(started_utc, time.time()) if started_utc is not None else time.time()
        with self._lock:
            turn = self._active_turn
            turn_id = str(turn.get("turn_id")) if turn else ""
            rid = str(request_id or uuid.uuid4().hex)
            # A duplicate id (retry reusing api_request_id) still needs its own row.
            if rid in self._requests_by_id:
                rid = f"{rid}:{uuid.uuid4().hex[:6]}"
            attempt = max(1, _opt_int(attempt) or 1)
            rec: dict[str, Any] = {
                "request_id": rid,
                "turn_id": turn_id,
                "session_id": self.session_id,
                "role": str(role or "direct"),
                "task": str(task or ""),
                "model": str(model or ""),
                "provider": str(provider or ""),
                "api_mode": str(api_mode or ""),
                "streaming": bool(streaming),
                "attempt": attempt,
                "started_at_utc": now_utc,
                "ended_at_utc": None,
                "start_mono": now_mono,
                "first_chunk_mono": None,
                "first_content_mono": None,
                "end_mono": None,
                "chunk_count": 0,
                "stall_count": 0,
                "max_inter_chunk_gap_s": None,
                "inter_chunk_gaps_s": deque(maxlen=MAX_INTER_CHUNK_GAPS),
                "status": "ok",
                "http_status": None,
                "finish_reason": None,
                "usage_available": False,
                "usage": None,
                "error_type": None,
                "error": None,
                "_last_chunk_mono": None,
            }
            self._requests.append(rec)
            self._requests_by_id[rid] = rec
            self._prune_index_locked(self._requests_by_id, self._requests, MAX_REQUEST_RECORDS)
            if len(self._requests) == 1 and self._parent_tel is not None and self._parent_subagent_id:
                with suppress(Exception):
                    self._parent_tel.record_child_first_llm(
                        self._parent_subagent_id, first_llm_mono=now_mono
                    )
            if turn is not None:
                turn["api_calls"] += 1
                if attempt > 1:
                    turn["retries"] += 1
                    self._append_debug_locked(
                        kind="retry",
                        message=f"retry attempt {attempt}",
                        reason="retry",
                        request_id=rid,
                        model=model,
                        provider=provider,
                        attempt=attempt,
                        turn_id=turn_id,
                    )
            return rid

    def note_chunk(
        self,
        request_id: Optional[str],
        *,
        mono: Optional[float] = None,
        is_progress: bool = False,
        has_content: bool = False,
    ) -> None:
        """Record one response chunk; ``is_progress`` prompt-progress frames never move TTFC."""
        if not request_id or is_progress:
            return
        now = _finite(mono, time.monotonic()) if mono is not None else time.monotonic()
        with self._lock:
            rec = self._requests_by_id.get(str(request_id))
            if rec is None or rec.get("end_mono") is not None:
                return
            last = rec.get("_last_chunk_mono")
            if last is not None:
                gap = max(0.0, now - _finite(last, now))
                rec["inter_chunk_gaps_s"].append(gap)
                previous_max = rec.get("max_inter_chunk_gap_s")
                if previous_max is None or gap > previous_max:
                    rec["max_inter_chunk_gap_s"] = gap
                if gap >= self.stall_threshold_s:
                    rec["stall_count"] += 1
                    turn = self._active_turn
                    if turn is not None and turn.get("turn_id") == rec.get("turn_id"):
                        turn["stalls"] += 1
                    self._append_debug_locked(
                        kind="stall",
                        message=f"inter-chunk gap {gap:.3f}s >= {self.stall_threshold_s:.1f}s",
                        reason="inter_chunk_gap",
                        request_id=rec.get("request_id"),
                        model=rec.get("model"),
                        provider=rec.get("provider"),
                        attempt=rec.get("attempt"),
                        duration_s=gap,
                        turn_id=rec.get("turn_id"),
                        timestamp_utc=rec.get("started_at_utc"),
                    )
            rec["_last_chunk_mono"] = now
            rec["chunk_count"] = int(rec.get("chunk_count") or 0) + 1
            if rec.get("first_chunk_mono") is None:
                rec["first_chunk_mono"] = now
            if has_content and rec.get("first_content_mono") is None:
                rec["first_content_mono"] = now

    def mark_partial_stream(self, request_id: Optional[str], *, message: str = "stream ended after partial delivery") -> None:
        if not request_id:
            return
        with self._lock:
            rec = self._requests_by_id.get(str(request_id))
            if rec is None:
                return
            rec["status"] = "partial_stream"
            self._append_debug_locked(
                kind="partial_stream",
                message=sanitize_telemetry_text(message) or "partial stream",
                reason="partial_stream",
                request_id=rec.get("request_id"),
                model=rec.get("model"),
                provider=rec.get("provider"),
                attempt=rec.get("attempt"),
                turn_id=rec.get("turn_id"),
            )

    def note_stream_event(
        self,
        kind: str,
        *,
        request_id: Optional[str] = None,
        message: str = "",
        reason: Optional[str] = None,
        duration_s: Optional[float] = None,
        http_status: Optional[int] = None,
        error: Any = None,
        reconnect: bool = False,
    ) -> None:
        """Record a retry/reconnect/stall/timeout/cancellation/partial/error event."""
        with self._lock:
            rec = self._requests_by_id.get(str(request_id)) if request_id else None
            turn_id = rec.get("turn_id") if rec else (self._active_turn or {}).get("turn_id")
            model = rec.get("model") if rec else None
            provider = rec.get("provider") if rec else None
            attempt = rec.get("attempt") if rec else None
            if reconnect:
                turn = self._active_turn
                if turn is not None and (not turn_id or turn.get("turn_id") == turn_id):
                    turn["reconnects"] += 1
            if error is not None and not message:
                message = str(error)
            self._append_debug_locked(
                kind=kind,
                message=sanitize_telemetry_text(message) or kind,
                reason=reason,
                request_id=request_id,
                model=model,
                provider=provider,
                attempt=attempt,
                duration_s=duration_s,
                http_status=http_status,
                turn_id=turn_id,
            )

    def note_backoff(
        self, duration_s: float, *, reason: str = "retry_backoff", end_mono: Optional[float] = None
    ) -> None:
        seconds = _finite(duration_s, 0.0)
        if seconds <= 0:
            return
        with self._lock:
            turn = self._active_turn
            if turn is None:
                return
            now = _finite(end_mono, time.monotonic()) if end_mono is not None else time.monotonic()
            turn["backoff_intervals"].append((max(0.0, now - seconds), now))

    def finish_request(
        self,
        request_id: Optional[str],
        *,
        response: Any = None,
        error: Any = None,
        streaming: Optional[bool] = None,
        status: Optional[str] = None,
        http_status: Optional[int] = None,
        finish_reason: Optional[str] = None,
        end_mono: Optional[float] = None,
    ) -> None:
        """Close a request, extracting CanonicalUsage from *response* when present."""
        if not request_id:
            return
        now = _finite(end_mono, time.monotonic()) if end_mono is not None else time.monotonic()
        with self._lock:
            rec = self._requests_by_id.get(str(request_id))
            if rec is None or rec.get("end_mono") is not None:
                return
            start = _finite(rec.get("start_mono"), now)
            rec["end_mono"] = max(start, now)
            rec["ended_at_utc"] = time.time()
            if streaming is not None:
                rec["streaming"] = bool(streaming)
            if status is None:
                status = self._classify_status(error)
            # A partial-stream marker set mid-flight wins over the generic "ok".
            if rec.get("status") == "partial_stream" and status == "ok":
                status = "partial_stream"
            rec["status"] = str(status)

            usage = None
            if response is not None:
                raw_usage = getattr(response, "usage", None)
                if raw_usage is not None:
                    with suppress(Exception):
                        from agent.usage_pricing import normalize_usage

                        usage = normalize_usage(
                            raw_usage,
                            provider=rec.get("provider") or None,
                            api_mode=rec.get("api_mode") or None,
                        )
            if usage is not None:
                rec["usage_available"] = True
                rec["usage"] = {
                    "uncached_input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                    "cache_read_tokens": int(getattr(usage, "cache_read_tokens", 0) or 0),
                    "cache_write_tokens": int(getattr(usage, "cache_write_tokens", 0) or 0),
                    "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
                    "reasoning_tokens": int(getattr(usage, "reasoning_tokens", 0) or 0),
                }
            if http_status is not None:
                rec["http_status"] = _opt_int(http_status)
            elif response is not None:
                rec["http_status"] = _opt_int(
                    getattr(response, "status_code", None)
                    or getattr(getattr(response, "response", None), "status_code", None)
                )
            if finish_reason is not None:
                rec["finish_reason"] = str(finish_reason)
            elif response is not None:
                rec["finish_reason"] = self._response_finish_reason(response)

            if error is not None:
                rec["error_type"] = type(error).__name__
                rec["error"] = sanitize_telemetry_text(error)

            turn = self._active_turn
            request_end = rec["end_mono"]
            # An LLM request's wall time counts no matter how it ended.
            if turn is not None and turn.get("turn_id") == rec.get("turn_id"):
                turn["llm_intervals"].append((start, request_end))
                if usage is not None:
                    _add_usage(turn["tokens"], usage)
                if rec.get("streaming"):
                    ttfc = self._request_ttfc(rec)
                    ttft = self._request_ttft(rec)
                    if ttfc is not None and turn.get("ttfc_s") is None:
                        turn["ttfc_s"] = ttfc
                    if ttft is not None:
                        if turn.get("ttft_s") is None:
                            turn["ttft_s"] = ttft
                        generation = max(0.0, request_end - _finite(rec.get("first_content_mono"), request_end))
                        turn["generation_s"] = _finite(turn.get("generation_s"), 0.0) + generation
                        turn["generation_seen"] = True
                        # Only streaming tokens over streaming generation feed tok/s; a
                        # non-streaming call in the same turn has no generation clock.
                        streaming_output = (
                            int(getattr(usage, "output_tokens", 0) or 0) if usage is not None else 0
                        )
                        if streaming_output > 0 and generation > 0:
                            turn["stream_output_tokens"] = (
                                _opt_int(turn.get("stream_output_tokens")) or 0
                            ) + streaming_output
                            turn["stream_generation_s"] = (
                                _opt_float(turn.get("stream_generation_s")) or 0.0
                            ) + generation
                if error is not None and turn.get("error") is None:
                    turn["error"] = sanitize_telemetry_text(error)

    @staticmethod
    def _classify_status(error: Any) -> str:
        if error is None:
            return "ok"
        name = type(error).__name__
        if isinstance(error, (KeyboardInterrupt, InterruptedError)) or name in {
            "CancelledError", "GeneratorExit",
        }:
            return "interrupted"
        text = f"{name} {error}".lower()
        if isinstance(error, TimeoutError) or "timeout" in text or "timed out" in text:
            return "timed_out"
        return "error"

    @staticmethod
    def _response_finish_reason(response: Any) -> Optional[str]:
        try:
            choices = getattr(response, "choices", None)
            if choices:
                reason = getattr(choices[0], "finish_reason", None)
                return str(reason) if reason else None
        except Exception:
            return None
        return None

    @staticmethod
    def _request_ttfc(rec: dict[str, Any]) -> Optional[float]:
        first = _opt_float(rec.get("first_chunk_mono"))
        start = _opt_float(rec.get("start_mono"))
        if first is None or start is None:
            return None
        return max(0.0, first - start)

    @staticmethod
    def _request_ttft(rec: dict[str, Any]) -> Optional[float]:
        first = _opt_float(rec.get("first_content_mono"))
        start = _opt_float(rec.get("start_mono"))
        if first is None or start is None:
            return None
        return max(0.0, first - start)

    # -- tools -------------------------------------------------------------

    def record_tool_start(
        self, *, tool_call_id: str, tool_name: str = "", start_mono: Optional[float] = None
    ) -> None:
        if not tool_call_id:
            return
        now = _finite(start_mono, time.monotonic()) if start_mono is not None else time.monotonic()
        with self._lock:
            self._tool_start_mono[str(tool_call_id)] = now
            if len(self._tool_start_mono) > MAX_TOOL_RECORDS * 2:
                # Drop oldest insertions; a finished call no longer needs its start.
                for key in list(self._tool_start_mono)[: MAX_TOOL_RECORDS]:
                    if key not in self._tools_by_id or self._tools_by_id[key].get("end_mono") is not None:
                        self._tool_start_mono.pop(key, None)

    def record_tool_end(
        self,
        *,
        tool_call_id: str,
        tool_name: str = "",
        status: str = "ok",
        is_error: bool = False,
        end_mono: Optional[float] = None,
        start_mono: Optional[float] = None,
    ) -> None:
        if not tool_call_id:
            return
        key = str(tool_call_id)
        now = _finite(end_mono, time.monotonic()) if end_mono is not None else time.monotonic()
        with self._lock:
            existing = self._tools_by_id.get(key)
            if existing is not None:
                if existing.get("end_mono") is None:
                    existing["end_mono"] = max(_finite(existing.get("start_mono"), now), now)
                    existing["status"] = str(status or "ok")
                    existing["is_error"] = bool(is_error)
                    existing["ended_at_utc"] = time.time()
                return
            start = (
                _finite(start_mono, now - 0.0)
                if start_mono is not None
                else _finite(self._tool_start_mono.pop(key, None), now)
            )
            turn = self._active_turn
            rec: dict[str, Any] = {
                "tool_call_id": key,
                "turn_id": str(turn.get("turn_id")) if turn else "",
                "tool_name": str(tool_name or ""),
                "started_at_utc": time.time() - max(0.0, now - start),
                "ended_at_utc": time.time(),
                "start_mono": start,
                "end_mono": max(start, now),
                "status": str(status or "ok"),
                "is_error": bool(is_error),
            }
            self._tools.append(rec)
            self._tools_by_id[key] = rec
            self._prune_index_locked(self._tools_by_id, self._tools, MAX_TOOL_RECORDS)
            if turn is not None:
                turn["tool_calls"] += 1
                if is_error:
                    turn["tool_failures"] += 1
                turn["tool_intervals"].append((rec["start_mono"], rec["end_mono"]))

    # -- compression -------------------------------------------------------

    def begin_compression(
        self,
        *,
        attempt_id: Optional[str] = None,
        trigger_source: str = "unknown",
        method: str = "none",
        start_mono: Optional[float] = None,
        started_utc: Optional[float] = None,
    ) -> str:
        now = _finite(start_mono, time.monotonic()) if start_mono is not None else time.monotonic()
        with self._lock:
            # An attempt that never reported completion is not still running.
            if self._open_compression is not None:
                self._finish_compression_locked(status="aborted", end_mono=now)
            attempt_id = str(attempt_id or uuid.uuid4().hex)
            if attempt_id in self._compressions_by_id:
                attempt_id = f"{attempt_id}:{uuid.uuid4().hex[:6]}"
            turn = self._active_turn
            rec: dict[str, Any] = {
                "attempt_id": attempt_id,
                "turn_id": str(turn.get("turn_id")) if turn else "",
                "trigger_source": str(trigger_source or "unknown"),
                "method": str(method or "none"),
                "status": "running",
                "started_at_utc": _finite(started_utc, time.time()) if started_utc is not None else time.time(),
                "start_mono": now,
                "end_mono": None,
                "tokens_before": None,
                "tokens_after": None,
                "tokens_reclaimed": None,
                "messages_before": None,
                "messages_after": None,
                "fallback_used": False,
                "_turn_ref": turn,
            }
            self._compressions.append(rec)
            self._compressions_by_id[attempt_id] = rec
            self._prune_index_locked(self._compressions_by_id, self._compressions, MAX_COMPRESSION_RECORDS)
            self._open_compression = rec
            return attempt_id

    def finish_compression(
        self,
        *,
        attempt_id: Optional[str] = None,
        status: str = "completed",
        method: Optional[str] = None,
        tokens_before: Any = None,
        tokens_after: Any = None,
        tokens_reclaimed: Any = None,
        messages_before: Any = None,
        messages_after: Any = None,
        fallback_used: Optional[bool] = None,
        end_mono: Optional[float] = None,
    ) -> None:
        now = _finite(end_mono, time.monotonic()) if end_mono is not None else time.monotonic()
        with self._lock:
            rec = self._compressions_by_id.get(str(attempt_id)) if attempt_id else self._open_compression
            if rec is None:
                return
            if method is not None:
                rec["method"] = str(method)
            rec["status"] = str(status or rec.get("status") or "completed")
            if tokens_before is not None:
                rec["tokens_before"] = _opt_int(tokens_before)
            if tokens_after is not None:
                rec["tokens_after"] = _opt_int(tokens_after)
            if tokens_reclaimed is not None:
                rec["tokens_reclaimed"] = _opt_int(tokens_reclaimed)
            if messages_before is not None:
                rec["messages_before"] = _opt_int(messages_before)
            if messages_after is not None:
                rec["messages_after"] = _opt_int(messages_after)
            if fallback_used is not None:
                rec["fallback_used"] = bool(fallback_used)
            elif rec.get("method") in {"deterministic_fallback", "aux_fallback_main"}:
                rec["fallback_used"] = True
            if rec.get("end_mono") is None:
                rec["end_mono"] = max(_finite(rec.get("start_mono"), now), now)
                _turn = rec.pop("_turn_ref", None)
                if isinstance(_turn, dict) and _turn.get("turn_id"):
                    _turn["compression_intervals"].append((_finite(rec.get("start_mono"), now), rec["end_mono"]))
            if self._open_compression is rec:
                self._open_compression = None

    def _finish_compression_locked(self, *, status: str, end_mono: float) -> None:
        rec = self._open_compression
        if rec is None:
            return
        rec["status"] = str(status)
        rec["end_mono"] = max(_finite(rec.get("start_mono"), end_mono), end_mono)
        _turn = rec.pop("_turn_ref", None)
        if isinstance(_turn, dict) and _turn.get("turn_id"):
            _turn["compression_intervals"].append((_finite(rec.get("start_mono"), end_mono), rec["end_mono"]))
        self._open_compression = None

    def record_compression_fallback(self, *, attempt_id: Optional[str], method: Optional[str] = None) -> None:
        with self._lock:
            rec = self._compressions_by_id.get(str(attempt_id)) if attempt_id else self._open_compression
            if rec is None:
                return
            rec["fallback_used"] = True
            if method:
                rec["method"] = str(method)

    # -- delegation --------------------------------------------------------

    def record_child_dispatch(
        self,
        *,
        subagent_id: str,
        child_session_id: str = "",
        parent_session_id: str = "",
        batch_id: Optional[str] = None,
        task_index: int = 0,
        role: str = "",
        depth: int = 1,
        model: str = "",
        provider: str = "",
        dispatch_mono: Optional[float] = None,
        dispatched_utc: Optional[float] = None,
    ) -> str:
        now = _finite(dispatch_mono, time.monotonic()) if dispatch_mono is not None else time.monotonic()
        with self._lock:
            key = str(subagent_id or uuid.uuid4().hex)
            existing = self._children_by_subagent.get(key)
            if existing is not None and existing.get("end_mono") is None:
                return key
            turn = self._active_turn
            rec: dict[str, Any] = {
                "subagent_id": key,
                "child_session_id": str(child_session_id or ""),
                "parent_session_id": str(parent_session_id or self.session_id),
                "batch_id": str(batch_id) if batch_id else None,
                "task_index": _opt_int(task_index) or 0,
                "role": str(role or ""),
                "depth": max(1, _opt_int(depth) or 1),
                "model": str(model or ""),
                "provider": str(provider or ""),
                "status": "running",
                "exit_reason": None,
                "truncated": False,
                "dispatched_at_utc": _finite(dispatched_utc, time.time()) if dispatched_utc is not None else time.time(),
                "started_at_utc": None,
                "ended_at_utc": None,
                "dispatch_mono": now,
                "start_mono": None,
                "first_llm_mono": None,
                "end_mono": None,
                "api_calls": 0,
                "tool_calls": 0,
                "tokens": _new_token_acc(),
                "estimated_cost_usd": None,
                "actual_cost_usd": None,
                "cost_status": None,
                "error": None,
                "_turn_ref": turn,
            }
            self._children.append(rec)
            self._children_by_subagent[key] = rec
            self._prune_index_locked(self._children_by_subagent, self._children, MAX_CHILD_RECORDS)
            if self._first_delegation_mono is None:
                self._first_delegation_mono = now
            return key

    def record_child_start(
        self, subagent_id: str, *, start_mono: Optional[float] = None, started_utc: Optional[float] = None
    ) -> None:
        now = _finite(start_mono, time.monotonic()) if start_mono is not None else time.monotonic()
        with self._lock:
            rec = self._children_by_subagent.get(str(subagent_id))
            if rec is None or rec.get("start_mono") is not None:
                return
            rec["start_mono"] = now
            rec["started_at_utc"] = _finite(started_utc, time.time()) if started_utc is not None else time.time()

    def record_child_first_llm(self, subagent_id: str, *, first_llm_mono: Optional[float] = None) -> None:
        now = _finite(first_llm_mono, time.monotonic()) if first_llm_mono is not None else time.monotonic()
        with self._lock:
            rec = self._children_by_subagent.get(str(subagent_id))
            if rec is None or rec.get("first_llm_mono") is not None:
                return
            rec["first_llm_mono"] = now

    def record_child_end(
        self,
        subagent_id: str,
        *,
        status: str = "completed",
        api_calls: Any = 0,
        tool_calls: Any = 0,
        tokens: Optional[dict[str, Any]] = None,
        estimated_cost_usd: Any = None,
        actual_cost_usd: Any = None,
        cost_status: Any = None,
        error: Any = None,
        exit_reason: Any = None,
        truncated: Any = None,
        end_mono: Optional[float] = None,
        ended_utc: Optional[float] = None,
    ) -> None:
        now = _finite(end_mono, time.monotonic()) if end_mono is not None else time.monotonic()
        with self._lock:
            rec = self._children_by_subagent.get(str(subagent_id))
            if rec is None:
                return
            if rec.get("end_mono") is not None:
                return
            rec["status"] = str(status or "completed")
            rec["exit_reason"] = str(exit_reason) if exit_reason else None
            rec["truncated"] = bool(truncated) or rec.get("exit_reason") == "max_iterations"
            rec["api_calls"] = max(0, _opt_int(api_calls) or 0)
            rec["tool_calls"] = max(0, _opt_int(tool_calls) or 0)
            if isinstance(tokens, dict):
                for key in (
                    "uncached_input_tokens", "cache_read_tokens", "cache_write_tokens",
                    "output_tokens", "reasoning_tokens",
                ):
                    rec["tokens"][key] = max(0, _opt_int(tokens.get(key)) or 0)
                if tokens.get("available") or any(rec["tokens"][k] for k in rec["tokens"] if k != "available"):
                    rec["tokens"]["available"] = True
            rec["estimated_cost_usd"] = _opt_float(estimated_cost_usd)
            rec["actual_cost_usd"] = _opt_float(actual_cost_usd)
            rec["cost_status"] = str(cost_status) if cost_status else None
            rec["error"] = sanitize_telemetry_text(error) if error else None
            rec["end_mono"] = max(_finite(rec.get("start_mono") or rec.get("dispatch_mono"), now), now)
            rec["ended_at_utc"] = _finite(ended_utc, time.time()) if ended_utc is not None else time.time()
            turn = rec.pop("_turn_ref", None)
            if isinstance(turn, dict):
                start = rec.get("start_mono") or rec.get("dispatch_mono")
                if turn.get("turn_id") and start is not None:
                    turn["delegation_intervals"].append((_finite(start, now), rec["end_mono"]))

    # -- debug -------------------------------------------------------------

    def _append_debug_locked(
        self,
        *,
        kind: str,
        message: str,
        reason: Optional[str] = None,
        request_id: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        attempt: Optional[int] = None,
        http_status: Optional[int] = None,
        duration_s: Optional[float] = None,
        turn_id: Optional[str] = None,
        timestamp_utc: Optional[float] = None,
    ) -> None:
        self._debug_events.append(
            {
                "timestamp_utc": _opt_float(timestamp_utc) or time.time(),
                "kind": str(kind),
                "turn_id": str(turn_id) if turn_id else None,
                "request_id": str(request_id) if request_id else None,
                "model": str(model) if model else None,
                "provider": str(provider) if provider else None,
                "attempt": _opt_int(attempt),
                "http_status": _opt_int(http_status),
                "duration_s": _opt_float(duration_s),
                "reason": sanitize_telemetry_text(reason, max_chars=120) if reason else None,
                "message": sanitize_telemetry_text(message) or str(kind),
            }
        )

    # -- snapshot ----------------------------------------------------------

    def snapshot(
        self, *, now_mono: Optional[float] = None, now_utc: Optional[float] = None
    ) -> dict[str, Any]:
        """Deep-copy the session state into a JSON-safe dict (safe mid-stream)."""
        with self._lock:
            now_m = _opt_float(now_mono)
            now_u = _opt_float(now_utc)
            now_m = time.monotonic() if now_m is None else now_m
            now_u = time.time() if now_u is None else now_u
            turns = [self._turn_view(t, now_m) for t in self._turns]
            active_view = None
            if self._active_turn is not None:
                active_view = self._turn_view(self._active_turn, now_m, running=True)
                turns.append(active_view)
            requests = [self._request_view(r, now_m) for r in self._requests]
            tools = [self._tool_view(t) for t in self._tools]
            compressions = [self._compression_view(c, now_m) for c in self._compressions]
            children = [self._child_view(c, now_m) for c in self._children]
            debug_events = [dict(e) for e in self._debug_events]

            first_delegation = self._first_delegation_mono
            time_to_first_delegation = (
                max(0.0, first_delegation - self._session_started_mono)
                if first_delegation is not None
                else None
            )
            turn_to_first_delegation = (
                max(0.0, first_delegation - self._first_turn_start_mono)
                if first_delegation is not None and self._first_turn_start_mono is not None
                else None
            )
            return {
                "session_started_mono": self._session_started_mono,
                "session_started_utc": self._session_started_utc,
                "stall_threshold_s": self.stall_threshold_s,
                "session_id": self.session_id,
                "active_turn": active_view,
                "turns": turns,
                "requests": requests,
                "tools": tools,
                "compressions": compressions,
                "children": children,
                "debug_events": debug_events,
                "first_delegation_mono": first_delegation,
                "time_to_first_delegation_s": time_to_first_delegation,
                "turn_to_first_delegation_s": turn_to_first_delegation,
            }

    def _turn_view(self, turn: dict[str, Any], now_mono: float, *, running: bool = False) -> dict[str, Any]:
        start = _finite(turn.get("start_mono"), now_mono)
        end = now_mono if running else _finite(turn.get("end_mono"), now_mono)
        end = max(start, end)
        llm = list(clip_intervals(turn.get("llm_intervals") or (), start, end))
        tool = list(clip_intervals(turn.get("tool_intervals") or (), start, end))
        compression = list(clip_intervals(turn.get("compression_intervals") or (), start, end))
        delegation = list(clip_intervals(turn.get("delegation_intervals") or (), start, end))
        backoff = list(clip_intervals(turn.get("backoff_intervals") or (), start, end))
        combined = llm + tool + compression + delegation + backoff
        duration = max(0.0, end - start)
        runtime_overhead = max(0.0, duration - union_duration(combined))
        acc = turn.get("tokens") or _new_token_acc()
        tokens = _token_bucket(acc)
        generation = turn.get("generation_s") if turn.get("generation_seen") else None
        stream_output = _opt_int(turn.get("stream_output_tokens"))
        stream_generation = _opt_float(turn.get("stream_generation_s"))
        output_tok_per_s = (
            (stream_output / stream_generation)
            if stream_output
            and stream_output > 0
            and stream_generation is not None
            and stream_generation > 0
            else None
        )
        return {
            "turn_id": str(turn.get("turn_id") or ""),
            "task_id": str(turn.get("task_id") or ""),
            "session_id": str(turn.get("session_id") or ""),
            "status": "running" if running else str(turn.get("status") or "completed"),
            "exit_reason": turn.get("exit_reason"),
            "started_at_utc": _opt_float(turn.get("started_at_utc")),
            "ended_at_utc": None if running else _opt_float(turn.get("ended_at_utc")),
            "start_mono": start,
            "end_mono": end,
            "duration_s": duration,
            "llm_intervals": llm,
            "tool_intervals": tool,
            "compression_intervals": compression,
            "delegation_intervals": delegation,
            "backoff_intervals": backoff,
            "llm_wall_s": union_duration(llm),
            "tool_wall_s": union_duration(tool),
            "tool_aggregate_s": aggregate_duration(tool),
            "compression_wall_s": union_duration(compression),
            "delegation_wall_s": union_duration(delegation),
            "backoff_wall_s": union_duration(backoff),
            "runtime_overhead_s": runtime_overhead,
            "api_calls": int(turn.get("api_calls") or 0),
            "retries": int(turn.get("retries") or 0),
            "reconnects": int(turn.get("reconnects") or 0),
            "stalls": int(turn.get("stalls") or 0),
            "tool_calls": int(turn.get("tool_calls") or 0),
            "tool_failures": int(turn.get("tool_failures") or 0),
            "ttfc_s": _opt_float(turn.get("ttfc_s")),
            "ttft_s": _opt_float(turn.get("ttft_s")),
            "generation_s": _opt_float(generation),
            "output_tok_per_s": output_tok_per_s,
            "tokens": tokens,
            "error": turn.get("error"),
        }

    def _request_view(self, rec: dict[str, Any], now_mono: float) -> dict[str, Any]:
        start = _finite(rec.get("start_mono"), now_mono)
        end = _finite(rec.get("end_mono"), now_mono) if rec.get("end_mono") is not None else now_mono
        end = max(start, end)
        streaming = bool(rec.get("streaming"))
        usage = rec.get("usage") or {}
        return {
            "request_id": str(rec.get("request_id") or ""),
            "turn_id": str(rec.get("turn_id") or ""),
            "session_id": str(rec.get("session_id") or ""),
            "role": str(rec.get("role") or "direct"),
            "task": str(rec.get("task") or ""),
            "model": str(rec.get("model") or ""),
            "provider": str(rec.get("provider") or ""),
            "api_mode": str(rec.get("api_mode") or ""),
            "streaming": streaming,
            "attempt": int(rec.get("attempt") or 1),
            "started_at_utc": _opt_float(rec.get("started_at_utc")),
            "ended_at_utc": _opt_float(rec.get("ended_at_utc")),
            "start_mono": start,
            "first_chunk_mono": _opt_float(rec.get("first_chunk_mono")),
            "first_content_mono": _opt_float(rec.get("first_content_mono")),
            "end_mono": end,
            "latency_s": max(0.0, end - start),
            "ttfc_s": self._request_ttfc(rec) if streaming else None,
            "ttft_s": self._request_ttft(rec) if streaming else None,
            "generation_s": (
                max(0.0, end - _finite(rec.get("first_content_mono"), end))
                if streaming and rec.get("first_content_mono") is not None
                else None
            ),
            "chunk_count": int(rec.get("chunk_count") or 0),
            "stall_count": int(rec.get("stall_count") or 0),
            "max_inter_chunk_gap_s": _opt_float(rec.get("max_inter_chunk_gap_s")),
            "inter_chunk_gaps_s": [round(float(g), 6) for g in list(rec.get("inter_chunk_gaps_s") or ())],
            "status": str(rec.get("status") or "ok"),
            "http_status": _opt_int(rec.get("http_status")),
            "finish_reason": rec.get("finish_reason"),
            "usage_available": bool(rec.get("usage_available")),
            "uncached_input_tokens": _opt_int(usage.get("uncached_input_tokens")) if usage else None,
            "cache_read_tokens": _opt_int(usage.get("cache_read_tokens")) if usage else None,
            "cache_write_tokens": _opt_int(usage.get("cache_write_tokens")) if usage else None,
            "output_tokens": _opt_int(usage.get("output_tokens")) if usage else None,
            "reasoning_tokens": _opt_int(usage.get("reasoning_tokens")) if usage else None,
            "error_type": rec.get("error_type"),
            "error": rec.get("error"),
        }

    def _tool_view(self, rec: dict[str, Any]) -> dict[str, Any]:
        start = _finite(rec.get("start_mono"), 0.0)
        end = _finite(rec.get("end_mono"), start) if rec.get("end_mono") is not None else start
        end = max(start, end)
        return {
            "tool_call_id": str(rec.get("tool_call_id") or ""),
            "turn_id": str(rec.get("turn_id") or ""),
            "tool_name": str(rec.get("tool_name") or ""),
            "started_at_utc": _opt_float(rec.get("started_at_utc")),
            "ended_at_utc": _opt_float(rec.get("ended_at_utc")),
            "start_mono": start,
            "end_mono": end,
            "duration_s": max(0.0, end - start),
            "status": str(rec.get("status") or "ok"),
            "is_error": bool(rec.get("is_error")),
        }

    def _compression_view(self, rec: dict[str, Any], now_mono: float) -> dict[str, Any]:
        start = _opt_float(rec.get("start_mono"))
        end = _opt_float(rec.get("end_mono"))
        if start is not None and end is None and rec.get("status") == "running":
            end = now_mono
        duration = max(0.0, end - start) if start is not None and end is not None else None
        return {
            "attempt_id": str(rec.get("attempt_id") or ""),
            "trigger_source": str(rec.get("trigger_source") or "unknown"),
            "method": str(rec.get("method") or "none"),
            "status": str(rec.get("status") or "unknown"),
            "started_at_utc": _opt_float(rec.get("started_at_utc")),
            "duration_s": duration,
            "start_mono": start,
            "end_mono": end,
            "tokens_before": _opt_int(rec.get("tokens_before")),
            "tokens_after": _opt_int(rec.get("tokens_after")),
            "tokens_reclaimed": _opt_int(rec.get("tokens_reclaimed")),
            "messages_before": _opt_int(rec.get("messages_before")),
            "messages_after": _opt_int(rec.get("messages_after")),
            "fallback_used": bool(rec.get("fallback_used")),
        }

    def _child_view(self, rec: dict[str, Any], now_mono: float) -> dict[str, Any]:
        dispatch = _finite(rec.get("dispatch_mono"), now_mono)
        start = _opt_float(rec.get("start_mono"))
        end = _opt_float(rec.get("end_mono"))
        running = end is None
        if running:
            end = now_mono
        first_llm = _opt_float(rec.get("first_llm_mono"))
        queue_wait = max(0.0, start - dispatch) if start is not None else None
        startup = max(0.0, first_llm - start) if first_llm is not None and start is not None else None
        duration = max(0.0, end - (start if start is not None else dispatch))
        return {
            "subagent_id": str(rec.get("subagent_id") or ""),
            "child_session_id": str(rec.get("child_session_id") or ""),
            "parent_session_id": str(rec.get("parent_session_id") or ""),
            "batch_id": rec.get("batch_id"),
            "task_index": int(rec.get("task_index") or 0),
            "role": str(rec.get("role") or ""),
            "depth": int(rec.get("depth") or 1),
            "model": str(rec.get("model") or ""),
            "provider": str(rec.get("provider") or ""),
            "status": "running" if running else str(rec.get("status") or "completed"),
            "exit_reason": rec.get("exit_reason"),
            "truncated": bool(rec.get("truncated")),
            "dispatched_at_utc": _opt_float(rec.get("dispatched_at_utc")),
            "started_at_utc": _opt_float(rec.get("started_at_utc")),
            "ended_at_utc": None if running else _opt_float(rec.get("ended_at_utc")),
            "dispatch_mono": dispatch,
            "start_mono": start,
            "first_llm_mono": first_llm,
            "end_mono": end,
            "queue_wait_s": queue_wait,
            "startup_overhead_s": startup,
            "duration_s": duration,
            "api_calls": int(rec.get("api_calls") or 0),
            "tool_calls": int(rec.get("tool_calls") or 0),
            "tokens": _token_bucket(rec.get("tokens") or _new_token_acc()),
            "estimated_cost_usd": _opt_float(rec.get("estimated_cost_usd")),
            "actual_cost_usd": _opt_float(rec.get("actual_cost_usd")),
            "cost_status": rec.get("cost_status"),
            "error": rec.get("error"),
        }

    @staticmethod
    def _prune_index_locked(index: dict[str, dict[str, Any]], ring: deque[dict[str, Any]], cap: int) -> None:
        """Drop index entries whose records fell out of the bounded ring."""
        if len(index) <= cap:
            return
        live = {id(rec) for rec in ring}
        for key in [k for k, rec in index.items() if id(rec) not in live]:
            index.pop(key, None)


# ---------------------------------------------------------------------------
# Attachment & compressor binding
# ---------------------------------------------------------------------------

_CREATE_LOCK = threading.RLock()
# Compressors do not hold a back-reference to their agent; bind them here when
# telemetry is attached so compression hooks can find the live recorder.
_COMPRESSOR_TELEMETRY: weakref.WeakKeyDictionary[Any, SessionTelemetry] = weakref.WeakKeyDictionary()


def get_or_create_telemetry(agent: Any) -> SessionTelemetry:
    """Return the agent's recorder, creating and binding it on first use."""
    existing = getattr(agent, "_session_telemetry", None)
    if isinstance(existing, SessionTelemetry):
        return existing
    with _CREATE_LOCK:
        existing = getattr(agent, "_session_telemetry", None)
        if not isinstance(existing, SessionTelemetry):
            existing = SessionTelemetry(
                session_id=str(getattr(agent, "session_id", "") or ""),
                task_id=str(getattr(agent, "_task_id", "") or ""),
            )
            agent._session_telemetry = existing
        _bind_compressor(agent, existing)
        return existing


def _bind_compressor(agent: Any, telemetry: SessionTelemetry) -> None:
    compressor = getattr(agent, "context_compressor", None)
    if compressor is None:
        return
    with suppress(Exception):
        _COMPRESSOR_TELEMETRY[compressor] = telemetry


def telemetry_for_compressor(compressor: Any) -> Optional[SessionTelemetry]:
    """Live recorder bound to *compressor*, if any (fail-open: ``None``)."""
    try:
        return _COMPRESSOR_TELEMETRY.get(compressor)
    except Exception:
        return None


__all__ = [
    "MAX_INTERVALS_PER_TURN",
    "MAX_INTER_CHUNK_GAPS",
    "SessionTelemetry",
    "get_or_create_telemetry",
    "sanitize_telemetry_text",
    "telemetry_for_compressor",
]
