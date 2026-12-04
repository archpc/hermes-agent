"""Adaptive plain-text renderers for ``/stats`` and ``/tokens``.

Pure functions: no I/O, no agent imports, no terminal probing beyond the optional
``shutil.get_terminal_size`` default. Every renderer takes the deterministic
``StatsPayload`` dict produced by ``hermes_cli.stats_collector`` (contract:
``hermes_cli/stats_contract.py``) and returns a printable string.

Design rules
------------
* No Rich markup: the text is written with ``print()`` (or ``_cprint``), so
  ``[bold]``-style tags must never appear in the output.
* A missing measurement renders as ``n/a`` -- never as ``0``, ``0.0s`` or
  ``$0.00``. Zero is only shown when the collector actually measured zero.
* Narrow terminals (``width < 80``, e.g. a 50-72 column tmux pane) never
  overflow: tables fall back to one stacked ``key=value`` block per row and
  long prose wraps with a hanging indent.
* The output is byte-stable for a given payload/width pair, which keeps tests
  and ``/stats json`` diffs meaningful.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import textwrap
from datetime import datetime, timezone, UTC
from typing import Any, NamedTuple, Sequence

from hermes_cli.stats_contract import STATS_SCHEMA_VERSION, STATS_SUBCOMMANDS

NA = "n/a"
DEFAULT_WIDTH = 100
MIN_WIDTH = 40
MAX_WIDTH = 240

STATS_USAGE = f"/stats [{'|'.join(STATS_SUBCOMMANDS)}]"
_TOKENS_USAGE = "/tokens [json]"

# Compact provenance labels for cost cells (full words blow narrow tables).
_COST_LABELS = {
    "actual": "actual",
    "estimated": "est.",
    "included": "included",
    "unknown": "unknown",
    "mixed": "mixed",
    "partial": "partial",
}

# Belt-and-suspenders scrub for debug/last error strings. The CLI handler also
# runs ``agent.redact.redact_sensitive_text(..., force=True)`` over a rendered
# debug view; this local pass keeps a bare ``render_stats`` call from echoing a
# credential shape even when nothing else sanitized the payload.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), "sk-***"),
    (re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._\-]{8,}"), r"\1***"),
    (re.compile(r"(?i)\b(api[_-]?key|secret|password|access[_-]?token)\b(\s*[=:]\s*)\S+"), r"\1\2***"),
)


# ---------------------------------------------------------------------------
# Payload accessors (never raise on odd shapes)
# ---------------------------------------------------------------------------

def _d(value: Any) -> dict[str, Any]:
    """``value`` when it is a mapping-ish dict, else an empty dict."""
    return value if isinstance(value, dict) else {}


def _seq(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    return None if number is None else int(number)


def _clip(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Scalar formatting
# ---------------------------------------------------------------------------

def fmt_duration(value: Any) -> str:
    """``1.23s`` / ``120ms`` / ``1m 03.2s`` / ``1h 04m``; ``n/a`` when unmeasured."""
    seconds = _as_float(value)
    if seconds is None:
        return NA
    seconds = max(0.0, seconds)
    if seconds < 1.0:
        return f"{seconds * 1000.0:.0f}ms"
    if seconds < 10.0:
        return f"{seconds:.2f}s"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    if seconds < 3600.0:
        minutes = int(seconds // 60)
        return f"{minutes}m {seconds - minutes * 60:04.1f}s"
    hours = int(seconds // 3600)
    minutes = int((seconds - hours * 3600) // 60)
    return f"{hours}h {minutes:02d}m"


def fmt_tokens(value: Any, *, compact: bool = False) -> str:
    """Thousands-separated (or ``12.3k``/``1.2M``) token count; ``n/a`` when unmeasured."""
    count = _as_int(value)
    if count is None:
        return NA
    if not compact:
        return f"{count:,}"
    magnitude = abs(count)
    if magnitude < 1000:
        return f"{count}"
    if magnitude < 1_000_000:
        return f"{count / 1000.0:.1f}k".replace(".0k", "k")
    if magnitude < 1_000_000_000:
        return f"{count / 1e6:.1f}M".replace(".0M", "M")
    return f"{count / 1e9:.1f}B".replace(".0B", "B")


def fmt_percent(value: Any, *, digits: int = 1, scaled: bool = True) -> str:
    """``33.1%`` from a 0..1 fraction (or from a percent number when ``scaled=False``)."""
    number = _as_float(value)
    if number is None:
        return NA
    shown = number if not scaled else number * 100.0
    return f"{shown:.{digits}f}%"


def fmt_count(value: Any) -> str:
    count = _as_int(value)
    return NA if count is None else f"{count:,}"


def fmt_usd(value: Any) -> str:
    amount = _as_float(value)
    return NA if amount is None else f"${amount:,.4f}"


def fmt_cost(cost: Any) -> str:
    """``$0.1234 (est.)`` -- the display amount plus its provenance label."""
    data = _d(cost)
    display = _as_float(data.get("display_usd"))
    if display is None:
        display = _as_float(data.get("actual_usd"))
    if display is None:
        display = _as_float(data.get("estimated_usd"))
    status = str(data.get("status") or "").strip().lower()
    label = _COST_LABELS.get(status, status)
    if display is None:
        if not status or status == "unknown":
            return NA
        return f"{NA} ({label})"
    if not label:
        return fmt_usd(display)
    return f"{fmt_usd(display)} ({label})"


def fmt_distribution(dist: Any, *, field: str = "p50") -> str:
    data = _d(dist)
    return fmt_duration(data.get(field))


def fmt_clock(value: Any) -> str:
    """``HH:MM:SS`` UTC for an epoch timestamp or an ISO string; ``n/a`` otherwise."""
    epoch = _as_float(value)
    if epoch is not None and epoch > 0:
        try:
            return datetime.fromtimestamp(epoch, tz=UTC).strftime("%H:%M:%SZ")
        except (OverflowError, OSError, ValueError):
            return NA
    if isinstance(value, str) and value.strip():
        text = value.strip()
        if "T" in text:
            return _clip(text.split("T", 1)[1], 9)
        return _clip(text, 9)
    return NA


def fmt_share(part: Any, whole: Any) -> str:
    """``37.5%`` of ``whole``; ``n/a`` when either side is unmeasured or ``whole <= 0``."""
    numerator = _as_float(part)
    denominator = _as_float(whole)
    if numerator is None or denominator is None or denominator <= 0:
        return NA
    return f"{max(0.0, numerator) / denominator * 100.0:.1f}%"


def _scrub(text: Any, *, limit: int = 0, force: bool = False) -> str:
    """Redact guarded credential shapes and flatten newlines for one-line cells.

    ``force=True`` also runs the canonical, env-independent telemetry sanitizer so a bare
    ``render_stats`` call cannot echo a secret even when the payload was assembled by hand
    (or by a caller that ignored the collector's own sanitization).
    """
    if text is None:
        return ""
    value = str(text).replace("\r", " ").replace("\n", " ").strip()
    if force:
        try:
            from agent.session_telemetry import sanitize_telemetry_text

            value = sanitize_telemetry_text(value, max_chars=max(limit, 500) or 500) or ""
        except Exception:
            pass
    for pattern, replacement in _SECRET_PATTERNS:
        value = pattern.sub(replacement, value)
    return _clip(value, limit) if limit else value


# ---------------------------------------------------------------------------
# Layout primitives
# ---------------------------------------------------------------------------

class _Column(NamedTuple):
    title: str
    key: str = ""
    align: str = "right"   # "left" | "right"
    optional: bool = False  # droppable when the aligned table would overflow
    limit: int = 0          # hard cap for long free-text cells


def _resolve_width(width: int | None) -> int:
    if width is None:
        try:
            width = shutil.get_terminal_size((DEFAULT_WIDTH, 24)).columns
        except Exception:
            width = DEFAULT_WIDTH
    try:
        width = int(width)
    except (TypeError, ValueError):
        width = DEFAULT_WIDTH
    return max(MIN_WIDTH, min(width, MAX_WIDTH))


def _pad(text: str, width: int, align: str = "left") -> str:
    cell = _clip(str(text), width)
    return cell.rjust(width) if align == "right" else cell.ljust(width)


def _natural_widths(
    pairs: Sequence[tuple[_Column, Sequence[str]]],
) -> tuple[list[int], int]:
    widths = []
    for column, values in pairs:
        widest = max((len(v) for v in values), default=0)
        if column.limit:
            widest = min(widest, column.limit)
        widths.append(max(len(column.title), widest))
    total = sum(widths) + 2 * (len(widths) - 1)
    return widths, total


def _stacked_rows(
    columns: Sequence[_Column], rows: Sequence[Sequence[str]], width: int, indent: int,
) -> list[str]:
    """One wrapped ``key=value`` block per row -- the narrow-terminal fallback."""
    lines: list[str] = []
    body_width = max(16, width - indent)
    for row in rows:
        label = str(row[0]) if row else ""
        parts = []
        for column, cell in zip(columns[1:], row[1:]):
            key = column.key or column.title.lower().replace(" ", "-")
            parts.append(f"{key}={cell}")
        text = f"{label}  {'  '.join(parts)}".strip()
        wrapped = textwrap.wrap(
            text, width=body_width, subsequent_indent="  ",
            break_long_words=False, break_on_hyphens=False,
        ) or [""]
        lines.append(" " * indent + wrapped[0])
        lines.extend(" " * indent + chunk for chunk in wrapped[1:])
    return lines


def render_table(
    columns: Sequence[_Column],
    rows: Sequence[Sequence[str]],
    width: int,
    *,
    indent: int = 2,
) -> list[str]:
    """Render an aligned table, dropping optional columns then stacking when narrow."""
    if not rows or not columns:
        return []
    if width < 80:
        return _stacked_rows(columns, rows, width, indent)
    available = max(16, width - indent)
    kept: list[int] = list(range(len(columns)))
    while True:
        pairs = [(columns[index], [str(row[index]) for row in rows]) for index in kept]
        widths, total = _natural_widths(pairs)
        if total <= available or len(pairs) <= 1:
            break
        drop = next(
            (position for position in range(len(pairs) - 1, -1, -1) if pairs[position][0].optional),
            None,
        )
        if drop is None:
            return _stacked_rows(columns, rows, width, indent)
        kept.pop(drop)
    if total > available:
        return _stacked_rows(columns, rows, width, indent)

    lines = [" " * indent + "  ".join(
        _pad(column.title, widths[index], "left")
        for index, (column, _values) in enumerate(pairs)
    ).rstrip()]
    for row in rows:
        cells = [(str(row[original]), widths[index], pairs[index][0].align)
                 for index, original in enumerate(kept)]
        lines.append(" " * indent + "  ".join(
            _pad(cell, cell_width, align) for cell, cell_width, align in cells
        ).rstrip())
    return lines


def _kv_block(pairs: Sequence[tuple[str, str]], width: int, *, indent: int = 2) -> list[str]:
    """``Label  value`` lines with wrapped hanging indents."""
    if not pairs:
        return []
    label_width = min(max(len(label) for label, _v in pairs) + 2, 14)
    label_width = max(label_width, min(10, max(0, width - 24)))
    body_width = max(12, width - indent - label_width)
    lines: list[str] = []
    for label, value in pairs:
        text = str(value).strip()
        if not text:
            lines.append((" " * indent + f"{label:<{label_width}}").rstrip())
            continue
        wrapped = textwrap.wrap(
            text, width=body_width, break_long_words=False, break_on_hyphens=False,
        ) or [""]
        lines.append(" " * indent + f"{label:<{label_width}}" + wrapped[0])
        lines.extend(" " * (indent + label_width) + chunk for chunk in wrapped[1:])
    return lines


def _gauge(fraction: Any, width: int) -> str:
    value = _as_float(fraction)
    if value is None:
        return "[" + "-" * width + "]"
    filled = round(max(0.0, min(1.0, value)) * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _fit_lines(text: str, width: int) -> str:
    """Final guard: wrap any prose line that still exceeds *width* (tables already fit)."""
    out: list[str] = []
    for line in text.splitlines():
        if len(line) <= width or not line.strip():
            out.append(line)
            continue
        indent = len(line) - len(line.lstrip(" "))
        wrap = textwrap.wrap(
            line.strip(), width=max(16, width - indent), subsequent_indent=" " * indent,
            break_long_words=False, break_on_hyphens=False,
        ) or [line.strip()]
        out.append(" " * indent + wrap[0])
        out.extend(wrap[1:])
    return "\n".join(out)


def _header(title: str, width: int) -> list[str]:
    """Section heading plus a rule that never exceeds the terminal width."""
    rule = "-" * max(8, min(len(title) + 4, max(8, width - 2)))
    return [title, rule]


# ---------------------------------------------------------------------------
# Shared payload slices
# ---------------------------------------------------------------------------

def _token_bucket(payload: dict[str, Any], name: str) -> dict[str, Any]:
    return _d(_d(payload.get("tokens")).get(name))


def _bucket_row(label: str, bucket: Any) -> list[str]:
    data = _d(bucket)
    return [
        label,
        fmt_count(data.get("api_calls")),
        fmt_tokens(data.get("input_tokens"), compact=True),
        fmt_tokens(data.get("uncached_input_tokens"), compact=True),
        fmt_tokens(data.get("cache_read_tokens"), compact=True),
        fmt_tokens(data.get("cache_write_tokens"), compact=True),
        fmt_percent(data.get("cache_hit_rate")),
        fmt_tokens(data.get("output_tokens"), compact=True),
        fmt_tokens(data.get("reasoning_tokens"), compact=True),
        fmt_tokens(data.get("total_tokens"), compact=True),
    ]


def _turns_line(session: dict[str, Any]) -> str:
    total = _as_int(session.get("turn_count"))
    completed = _as_int(session.get("completed_turns"))
    failed = _as_int(session.get("failed_turns"))
    interrupted = _as_int(session.get("interrupted_turns"))
    if total is None and completed is None and failed is None:
        return NA
    parts = [f"turns {fmt_count(total)}"]
    detail = []
    # A historical DB-only session never live-tracked per-turn outcomes; printing
    # "(0 ok, 0 failed)" would claim every turn failed to complete.
    historical = bool(session.get("legacy_historical"))
    if completed is not None and not (historical and completed == 0 and not failed and not interrupted):
        detail.append(f"{completed} ok")
    if failed is not None and not (historical and failed == 0 and not completed and not interrupted):
        detail.append(f"{failed} failed")
    if interrupted:
        detail.append(f"{interrupted} interrupted")
    if detail:
        parts.append(f"({', '.join(detail)})")
    return " ".join(parts)


def _session_state(session: dict[str, Any]) -> str:
    state = "running" if session.get("agent_running") else "idle"
    extras = []
    if session.get("resumed"):
        extras.append("resumed")
    if session.get("legacy_historical"):
        extras.append("historical, no live timing")
    return state + (f" ({', '.join(extras)})" if extras else "")


def _payload_note(payload: dict[str, Any]) -> str:
    """A one-line warning when the live collector failed and a fallback was rendered."""
    error = payload.get("collector_error")
    if not error:
        return ""
    return f"Note: live stats collector failed ({_scrub(error, limit=160, force=True)}); showing fallback data."


# ---------------------------------------------------------------------------
# /stats -- compact session summary
# ---------------------------------------------------------------------------

def _join_fragments(parts: Sequence[str]) -> str:
    """Join measured fragments with two spaces, dropping unmeasured (``n/a``) ones."""
    kept = [part for part in parts if part and part != NA]
    return "  ".join(kept) if kept else NA


def _render_summary(payload: dict[str, Any], width: int) -> str:
    session = _d(payload.get("session"))
    timings = _d(payload.get("timings"))
    tokens = _d(payload.get("tokens"))
    context = _d(tokens.get("context"))
    cost = _d(_d(tokens.get("cost")).get("inclusive"))
    tools = _d(payload.get("tools"))
    children = _d(payload.get("children"))
    inclusive = _d(tokens.get("inclusive"))

    session_id = session.get("session_id")
    model = session.get("model") or NA
    provider = session.get("provider") or NA
    identity = (
        f"{_clip(str(session_id), 18) if session_id else NA}  "
        f"{model} ({provider})  {_session_state(session)}"
    )

    time_parts: list[str] = []
    for label, key in (("age", "session_age_s"), ("active", "active_wall_s"),
                       ("idle", "user_idle_s")):
        if _as_float(session.get(key)) is not None:
            time_parts.append(f"{label} {fmt_duration(session.get(key))}")
    time_parts.append(_turns_line(session))
    if _as_int(session.get("api_calls")) is not None:
        time_parts.append(f"api {fmt_count(session.get('api_calls'))}")
    if _as_int(session.get("tool_calls")) is not None:
        time_parts.append(f"tools {fmt_count(session.get('tool_calls'))}")

    latency = _d(timings.get("request_latency"))
    latency_parts: list[str] = []
    if latency:
        latency_parts += [f"p50 {fmt_duration(latency.get('p50'))}",
                          f"p95 {fmt_duration(latency.get('p95'))}"]
    if _d(timings.get("ttfc")):
        latency_parts.append(f"ttfc {fmt_duration_dict(timings.get('ttfc'))}")
    if _d(timings.get("ttft")):
        latency_parts.append(f"ttft {fmt_duration_dict(timings.get('ttft'))}")
    streaming_rate = _as_float(timings.get("streaming_output_tok_per_s"))
    e2e_rate = _as_float(timings.get("e2e_output_tok_per_s"))
    if streaming_rate is not None:
        latency_parts.append(f"{streaming_rate:.1f} tok/s streaming")
    elif e2e_rate is not None:
        latency_parts.append(f"{e2e_rate:.1f} tok/s e2e")

    if inclusive.get("available") is False:
        token_line = "no usage recorded"
    else:
        token_parts = []
        for label in ("direct", "auxiliary", "delegated"):
            total = _d(tokens.get(label)).get("total_tokens")
            if _as_int(total) is not None:
                short = "aux" if label == "auxiliary" else label
                token_parts.append(f"{short} {fmt_tokens(total, compact=True)}")
        token_parts.append(f"inclusive {fmt_tokens(inclusive.get('total_tokens'), compact=True)}")
        if _as_float(inclusive.get("cache_hit_rate")) is not None:
            token_parts.append(f"cache hit {fmt_percent(inclusive.get('cache_hit_rate'))}")
        token_line = _join_fragments(token_parts)

    occupancy = _occupancy(context)
    context_line = ""
    if _as_int(context.get("context_length")) is not None:
        context_line = (
            f"{fmt_tokens(context.get('used_tokens'), compact=True)} / "
            f"{fmt_tokens(context.get('context_length'), compact=True)}"
        )
    if occupancy is not None:
        context_line = f"{context_line} ({fmt_percent(occupancy)})".strip()
    context_line = context_line or NA

    tool_parts = []
    if _as_int(tools.get("total_calls")) is not None:
        tool_parts.append(f"{fmt_count(tools.get('total_calls'))} calls")
    if _as_int(tools.get("total_failures")) is not None:
        tool_parts.append(f"{fmt_count(tools.get('total_failures'))} failed")
    if _as_float(tools.get("wall_time_s")) is not None:
        tool_parts.append(f"wall {fmt_duration(tools.get('wall_time_s'))}")
    if _as_float(tools.get("aggregate_time_s")) is not None:
        tool_parts.append(f"agg {fmt_duration(tools.get('aggregate_time_s'))}")
    if _as_float(tools.get("concurrency_factor")) is not None:
        tool_parts.append(_fmt_factor(tools.get("concurrency_factor")))

    outcomes = _d(children.get("outcomes"))
    child_parts = []
    if _as_int(children.get("total_children")) is not None:
        child_parts.append(fmt_count(children.get("total_children")))
    if _as_float(children.get("wall_time_s")) is not None:
        child_parts.append(f"wall {fmt_duration(children.get('wall_time_s'))}")
    if _as_float(children.get("aggregate_execution_s")) is not None:
        child_parts.append(f"agg {fmt_duration(children.get('aggregate_execution_s'))}")
    if _as_float(children.get("effective_parallelism")) is not None:
        child_parts.append(_fmt_factor(children.get("effective_parallelism")))
    if _as_int(outcomes.get("completed")) is not None:
        child_parts.append(f"completed {fmt_count(outcomes.get('completed'))}")
    if _as_int(outcomes.get("failed")) is not None:
        child_parts.append(f"failed {fmt_count(outcomes.get('failed'))}")
    if _as_int(children.get("total_children")):
        child_parts.append(
            "first delegation "
            + _delegation_metric(_pick(
                children.get("time_to_first_delegation_s"),
                timings.get("time_to_first_delegation_s"),
            ))
        )

    generated = payload.get("generated_at_utc") or NA
    schema = payload.get("schema_version") or STATS_SCHEMA_VERSION

    pairs = [
        ("Session", identity),
        ("Time", _join_fragments(time_parts)),
        ("Latency", _join_fragments(latency_parts)),
        ("Tokens", token_line),
        ("Context", context_line),
        ("Cost", fmt_cost(cost)),
        ("Tools", _join_fragments(tool_parts)),
        ("Children", _join_fragments(child_parts)),
        ("Report", f"{generated}  schema {schema}"),
    ]
    lines = [f"Session stats  |  {model}  |  {provider}"]
    lines.extend(_kv_block(pairs, width))
    return "\n".join(lines)


def fmt_duration_dict(dist: Any, field: str = "p50") -> str:
    return fmt_duration(_d(dist).get(field))


def _fmt_factor(value: Any) -> str:
    """``x1.39`` parallelism ratio; ``n/a`` when the collector could not measure it."""
    factor = _as_float(value)
    return NA if factor is None else f"x{factor:.2f}"


def _delegation_metric(value: Any) -> str:
    """Delegation timings render as ``2.30s`` (scalar or distribution p50) or ``unavailable``."""
    if isinstance(value, dict):
        value = _d(value).get("p50")
    seconds = _as_float(value)
    return "unavailable" if seconds is None else fmt_duration(seconds)


def _pick(*values: Any) -> Any:
    """First value that is not ``None`` (keeps a measured ``0``)."""
    for value in values:
        if value is not None:
            return value
    return None


def _occupancy(context: dict[str, Any]) -> float | None:
    """Occupancy as a 0..1 fraction, preferring used/context over the reported percent."""
    used = _as_float(context.get("used_tokens"))
    total = _as_float(context.get("context_length"))
    if used is not None and total is not None and total > 0:
        return max(0.0, min(1.0, used / total))
    reported = _as_float(context.get("occupancy_pct"))
    if reported is None:
        return None
    # ``occupancy_pct`` is named as a percentage; tolerate a 0..1 fraction too.
    return max(0.0, min(1.0, reported / 100.0 if reported > 1.0 else reported))


# ---------------------------------------------------------------------------
# /stats last -- most recent turn
# ---------------------------------------------------------------------------

def _render_last(payload: dict[str, Any], width: int) -> str:
    turn = _d(payload.get("last_turn"))
    if not turn:
        return "No turns recorded for this session yet."
    status = str(turn.get("status") or NA)
    exit_reason = turn.get("exit_reason")
    turn_id = turn.get("turn_id")
    head = f"Last turn  {_clip(str(turn_id), 12) if turn_id else ''}  {status}".rstrip()
    if exit_reason:
        head += f"  exit: {_scrub(exit_reason, limit=60)}"

    duration = _as_float(turn.get("duration_s"))
    pairs = [
        ("Started", f"{fmt_clock(turn.get('started_at_utc'))}  ended {fmt_clock(turn.get('ended_at_utc'))}"
                    f"  duration {fmt_duration(duration)}"),
        ("Requests", f"api {fmt_count(turn.get('api_calls'))}  retries {fmt_count(turn.get('retries'))}"
                     f"  reconnects {fmt_count(turn.get('reconnects'))}  stalls {fmt_count(turn.get('stalls'))}"
                     f"  tools {fmt_count(turn.get('tool_calls'))} ({fmt_count(turn.get('tool_failures'))} failed)"),
    ]
    speeds = []
    if _as_float(turn.get("ttfc_s")) is not None:
        speeds.append(f"ttfc {fmt_duration(turn.get('ttfc_s'))}")
    if _as_float(turn.get("ttft_s")) is not None:
        speeds.append(f"ttft {fmt_duration(turn.get('ttft_s'))}")
    if _as_float(turn.get("generation_s")) is not None:
        speeds.append(f"generation {fmt_duration(turn.get('generation_s'))}")
    if _as_float(turn.get("output_tok_per_s")) is not None:
        speeds.append(f"{_as_float(turn.get('output_tok_per_s')):.1f} tok/s")
    pairs.append(("Speeds", "  ".join(speeds) if speeds else NA))

    bucket = _d(turn.get("tokens"))
    pairs.append(("Tokens", (
        f"in {fmt_tokens(bucket.get('input_tokens'))}"
        f" (cache {fmt_tokens(bucket.get('cache_read_tokens'))} @ {fmt_percent(bucket.get('cache_hit_rate'))})"
        f"  out {fmt_tokens(bucket.get('output_tokens'))}"
        f"  reasoning {fmt_tokens(bucket.get('reasoning_tokens'))}"
        f"  total {fmt_tokens(bucket.get('total_tokens'))}"
    )))

    phases = [
        ("llm", turn.get("llm_wall_s")),
        ("tools", turn.get("tool_wall_s")),
        ("compression", turn.get("compression_wall_s")),
        ("delegation", turn.get("delegation_wall_s")),
        ("backoff", turn.get("backoff_wall_s")),
        ("overhead", turn.get("runtime_overhead_s")),
    ]
    known = sum(v for _label, v in ((label, _as_float(value)) for label, value in phases) if v is not None)
    measured_any = any(_as_float(value) is not None for _label, value in phases)
    if duration is not None and measured_any:
        unaccounted = duration - known
        if unaccounted > 0.005:
            phases.append(("unaccounted", unaccounted))

    lines = [head]
    lines.extend(_kv_block(pairs, width))
    if measured_any:
        lines.append("")
        lines.append("Phases")
        rows = [
            [label, fmt_duration(value), fmt_share(value, duration)]
            for label, value in phases
        ]
        lines.extend(render_table(
            [_Column("Phase", align="left"), _Column("Wall"), _Column("Share")], rows, width,
        ))
        tool_agg = _as_float(turn.get("tool_aggregate_s"))
        tool_wall = _as_float(turn.get("tool_wall_s"))
        if tool_agg is not None:
            factor = None if not tool_wall else tool_agg / tool_wall
            lines.append(
                f"  tool aggregate {fmt_duration(tool_agg)}"
                f"  concurrency {_fmt_factor(factor)}"
            )
    error = turn.get("error")
    if error:
        lines.append("")
        lines.append("Error")
        lines.extend(_wrap_prose(_scrub(error, force=True), width, indent=2))
    return "\n".join(lines)


def _wrap_prose(text: str, width: int, *, indent: int = 2) -> list[str]:
    wrapped = textwrap.wrap(
        text, width=max(16, width - indent), break_long_words=False, break_on_hyphens=False,
    ) or [""]
    return [" " * indent + wrapped[0], *(" " * indent + chunk for chunk in wrapped[1:])]


# ---------------------------------------------------------------------------
# /stats tokens (and /tokens) -- token, context, cache, compression, cost
# ---------------------------------------------------------------------------

_TOKEN_COLUMNS = (
    _Column("Bucket", align="left"),
    _Column("Calls", key="calls"),
    _Column("Input", key="in"),
    _Column("Uncached", key="uncached", optional=True),
    _Column("Cache rd", key="cache_rd", optional=True),
    _Column("Cache wr", key="cache_wr", optional=True),
    _Column("Hit%", key="hit"),
    _Column("Output", key="out"),
    _Column("Reason", key="reason", optional=True),
    _Column("Total", key="total"),
)


def _render_tokens(payload: dict[str, Any], width: int) -> str:
    tokens = _d(payload.get("tokens"))
    context = _d(tokens.get("context"))
    compression = _d(tokens.get("compression"))
    costs = _d(tokens.get("cost"))

    lines = _header("Token accounting", width)
    lines.append("")
    rows = [
        _bucket_row("Direct", tokens.get("direct")),
        _bucket_row("Auxiliary", tokens.get("auxiliary")),
        _bucket_row("Delegated", tokens.get("delegated")),
        _bucket_row("Inclusive", tokens.get("inclusive")),
    ]
    lines.extend(render_table(_TOKEN_COLUMNS, rows, width))

    aux_tasks = _d(tokens.get("by_aux_task"))
    if aux_tasks:
        lines.append("")
        lines.append("Auxiliary by task")
        task_rows = [
            [
                str(task),
                fmt_count(_d(bucket).get("api_calls")),
                fmt_tokens(_d(bucket).get("input_tokens")),
                fmt_tokens(_d(bucket).get("output_tokens")),
                fmt_tokens(_d(bucket).get("total_tokens")),
            ]
            for task, bucket in sorted(aux_tasks.items())
        ]
        lines.extend(render_table(
            [_Column("Task", align="left"), _Column("Calls"), _Column("Input"),
             _Column("Output"), _Column("Total")],
            task_rows, width,
        ))

    lines.append("")
    occupancy = _occupancy(context)
    used = context.get("used_tokens")
    total = context.get("context_length")
    gauge_width = max(8, min(30, width - 58))
    remaining = context.get("remaining_tokens")
    if remaining is None:
        used_s, total_s = _as_float(used), _as_float(total)
        if used_s is not None and total_s is not None:
            remaining = max(0, int(total_s - used_s))
    lines.append(
        f"  context {fmt_tokens(used)} / {fmt_tokens(total)} tokens"
        f"  {fmt_percent(occupancy)} used  {_gauge(occupancy, gauge_width)}"
        f"  remaining {fmt_tokens(remaining)}"
    )

    lines.append("")
    reclaim = compression.get("tokens_reclaimed_total")
    compress_line = (
        f"  events {fmt_count(compression.get('count'))}"
        f"  fallback streak {fmt_count(compression.get('fallback_streak'))}"
        f"  ineffective {fmt_count(compression.get('ineffective_count'))}"
        f"  overload {fmt_count(compression.get('overload_streak'))}"
        f"  reclaimed {fmt_tokens(reclaim)} tokens"
        f"  before {fmt_tokens(compression.get('tokens_before_total'))}"
        f"  after {fmt_tokens(compression.get('tokens_after_total'))}"
    )
    lines.extend(_wrap_prose(compress_line.strip(), width))
    duration = _d(compression.get("duration"))
    if duration:
        lines.append(
            f"  duration p50 {fmt_duration(duration.get('p50'))}"
            f"  p95 {fmt_duration(duration.get('p95'))}"
            f"  max {fmt_duration(duration.get('max'))}"
        )
    events = [event for event in _seq(compression.get("events")) if isinstance(event, dict)]
    if events:
        lines.append("")
        lines.append("Recent compressions")
        event_rows = [
            [
                _scrub(event.get("trigger_source") or NA, limit=18),
                _scrub(event.get("method") or NA, limit=14),
                _scrub(event.get("status") or NA, limit=10),
                fmt_tokens(event.get("tokens_before"), compact=True),
                fmt_tokens(event.get("tokens_after"), compact=True),
                fmt_tokens(event.get("tokens_reclaimed"), compact=True),
                fmt_duration(event.get("duration_s")),
            ]
            for event in events[-5:]
        ]
        lines.extend(render_table(
            [_Column("Trigger", align="left"), _Column("Method", align="left"),
             _Column("Status", align="left"), _Column("Before", optional=True),
             _Column("After", optional=True), _Column("Reclaimed"), _Column("Dur")],
            event_rows, width,
        ))

    lines.append("")
    lines.append("Cost")
    cost_rows = [
        [
            str(name.capitalize()),
            fmt_cost(costs.get(name)),
            fmt_usd(_d(costs.get(name)).get("actual_usd")),
            fmt_usd(_d(costs.get(name)).get("estimated_usd")),
        ]
        for name in ("direct", "auxiliary", "delegated", "inclusive")
    ]
    lines.extend(render_table(
        [_Column("Bucket", align="left"), _Column("Cost", align="left", limit=22),
         _Column("Actual", optional=True), _Column("Estimated", optional=True)],
        cost_rows, width,
    ))
    provenance = costs.get("pricing_version") or costs.get("cost_source")
    if provenance:
        lines.append(f"  provenance {_scrub(provenance, limit=max(20, width - 16))}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# /stats tools
# ---------------------------------------------------------------------------

def _render_tools(payload: dict[str, Any], width: int) -> str:
    tools = _d(payload.get("tools"))
    lines = _header("Tool execution", width)
    total_calls = _as_int(tools.get("total_calls"))
    failures = _as_int(tools.get("total_failures"))
    failure_rate = (failures / total_calls) if failures is not None and total_calls else None
    lines.append(
        f"  calls {fmt_count(total_calls)}"
        f"  measured {fmt_count(tools.get('measured_calls'))}"
        f"  historical unmeasured {fmt_count(tools.get('historical_unmeasured_calls'))}"
        f"  failures {fmt_count(failures)} ({fmt_percent(failure_rate)})"
    )
    lines.append(
        f"  wall {fmt_duration(tools.get('wall_time_s'))}"
        f"  aggregate {fmt_duration(tools.get('aggregate_time_s'))}"
        f"  concurrency {_fmt_factor(tools.get('concurrency_factor'))}"
        f"  peak {fmt_count(tools.get('peak_concurrency'))}"
    )
    latency = _d(tools.get("latency"))
    lines.append(
        f"  latency p50 {fmt_duration(latency.get('p50'))}"
        f"  p95 {fmt_duration(latency.get('p95'))}"
        f"  max {fmt_duration(latency.get('max'))}"
    )

    by_tool = [row for row in _seq(tools.get("by_tool")) if isinstance(row, dict)]
    if not by_tool:
        lines.append("")
        lines.append("  no tool calls recorded")
        return "\n".join(lines)
    rows = []
    for row in sorted(
        by_tool,
        key=lambda item: (-(_as_float(item.get("aggregate_time_s")) or 0.0), -int(item.get("calls") or 0)),
    ):
        calls = _as_int(row.get("calls"))
        failed = _as_int(row.get("failures"))
        rate = _as_float(row.get("failure_rate"))
        if rate is None and calls and failed is not None:
            rate = failed / calls
        rows.append([
            _scrub(row.get("tool_name") or NA, limit=26),
            fmt_count(calls),
            fmt_count(failed),
            fmt_percent(rate),
            fmt_duration(row.get("aggregate_time_s")),
            fmt_duration(_d(row.get("latency")).get("p50")),
            fmt_duration(_d(row.get("latency")).get("p95")),
            fmt_duration(_d(row.get("latency")).get("max")),
        ])
    lines.append("")
    lines.extend(render_table(
        [_Column("Tool", align="left"), _Column("Calls"), _Column("Fail"),
         _Column("Fail%"), _Column("Agg", key="agg"), _Column("p50"),
         _Column("p95", optional=True), _Column("Max", optional=True)],
        rows, width,
    ))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# /stats models
# ---------------------------------------------------------------------------

def _render_models(payload: dict[str, Any], width: int) -> str:
    models = _d(payload.get("models"))
    groups = [row for row in _seq(models.get("by_model_role")) if isinstance(row, dict)]
    lines = _header("Model usage", width)
    if not groups:
        lines.append("")
        lines.append("  no per-model usage recorded for this session")
        return "\n".join(lines)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in groups:
        key = (
            str(row.get("model") or NA),
            str(row.get("provider") or NA),
            str(row.get("billing_mode") or NA),
        )
        grouped.setdefault(key, []).append(row)

    for (model, provider, billing), rows_in_group in grouped.items():
        lines.append("")
        lines.append(f"  {model}  |  {provider}  |  billing {billing}")
        table_rows = []
        for row in rows_in_group:
            bucket = _d(row.get("tokens"))
            latency = _d(row.get("request_latency"))
            ttft = _d(row.get("ttft"))
            rate = _as_float(row.get("streaming_output_tok_per_s"))
            table_rows.append([
                str(row.get("role") or NA),
                _scrub(row.get("task") or "-", limit=14),
                fmt_count(row.get("api_calls")),
                fmt_tokens(bucket.get("input_tokens")),
                fmt_percent(bucket.get("cache_hit_rate")),
                fmt_tokens(bucket.get("output_tokens")),
                fmt_tokens(bucket.get("reasoning_tokens")),
                fmt_duration(latency.get("p50")),
                fmt_duration(latency.get("p95")),
                fmt_duration(ttft.get("p50")),
                NA if rate is None else f"{rate:.1f}",
                fmt_cost(row.get("cost")),
            ])
        lines.extend(render_table(
            [_Column("Role", align="left"), _Column("Task", align="left", optional=True),
             _Column("Calls"), _Column("Input"), _Column("Hit%"), _Column("Output"),
             _Column("Reason", optional=True), _Column("p50"), _Column("p95"),
             _Column("TTFT", optional=True), _Column("tok/s", optional=True),
             _Column("Cost", align="left", limit=22)],
            table_rows, width, indent=4,
        ))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# /stats children
# ---------------------------------------------------------------------------

def _render_children(payload: dict[str, Any], width: int) -> str:
    children = _d(payload.get("children"))
    lines = _header("Delegated children", width)
    total = _as_int(children.get("total_children"))
    if not total:
        lines.append("")
        lines.append("  no delegated children in this session")
        return "\n".join(lines)

    outcomes = _d(children.get("outcomes"))
    outcome_text = "  ".join(
        f"{name} {fmt_count(outcomes.get(name))}"
        for name in ("completed", "running", "failed", "timeout", "interrupted", "error")
        if _as_int(outcomes.get(name))
    )
    truncated_count = _as_int(outcomes.get("truncated")) or 0
    if truncated_count:
        outcome_text = (outcome_text + f"  truncated {truncated_count} (max_iterations)").strip()
    lines.append(f"  children {fmt_count(total)}  {outcome_text or f'outcomes {NA}'}")
    lines.append(
        f"  execution aggregate {fmt_duration(children.get('aggregate_execution_s'))}"
        f"  wall {fmt_duration(children.get('wall_time_s'))}"
        f"  parallel {_fmt_factor(children.get('effective_parallelism'))}"
        f"  peak {fmt_count(children.get('peak_concurrency'))}"
    )
    timings = _d(payload.get("timings"))
    first_delegation = _pick(
        children.get("time_to_first_delegation_s"), timings.get("time_to_first_delegation_s"))
    first_turn_delegation = _pick(
        children.get("turn_to_first_delegation_s"), timings.get("turn_to_first_delegation_s"))
    delegation_line = f"  time to first delegation {_delegation_metric(first_delegation)}"
    if first_turn_delegation is not None:
        delegation_line += f"  turn-relative {_delegation_metric(first_turn_delegation)}"
    lines.append(delegation_line)
    for label, key in (("queue wait", "queue_wait"), ("startup", "startup_overhead"),
                       ("task duration", "task_duration")):
        dist = _d(children.get(key))
        if dist:
            lines.append(
                f"  {label} p50 {fmt_duration(dist.get('p50'))}"
                f"  p95 {fmt_duration(dist.get('p95'))}"
                f"  max {fmt_duration(dist.get('max'))}"
            )

    split = _d(children.get("coordinator_vs_delegated"))
    coordinator_tokens = _d(split.get("coordinator_tokens"))
    delegated_tokens = _d(split.get("delegated_tokens"))
    lines.append(
        f"  coordinator api {fmt_count(split.get('coordinator_api_calls'))}"
        f"  tokens {fmt_tokens(coordinator_tokens.get('total_tokens'), compact=True)}"
        f"  cost {fmt_cost(split.get('coordinator_cost'))}"
    )
    lines.append(
        f"  delegated api {fmt_count(split.get('delegated_api_calls'))}"
        f"  tokens {fmt_tokens(delegated_tokens.get('total_tokens'), compact=True)}"
        f"  share {fmt_percent(split.get('delegated_token_share'))}"
        f"  cost {fmt_cost(split.get('delegated_cost'))}"
    )

    warnings = [str(entry) for entry in _seq(children.get("orchestration_warnings")) if str(entry).strip()]
    if warnings:
        lines.append("")
        lines.append(f"  warnings ({len(warnings)})")
        for warning in warnings:
            lines.extend(_wrap_prose(_scrub(warning, force=True), width, indent=4))

    workers = [row for row in _seq(children.get("workers")) if isinstance(row, dict)]
    if workers:
        lines.append("")
        lines.append("Workers")
        rows = []
        for index, worker in enumerate(workers, start=1):
            worker_id = worker.get("subagent_id") or worker.get("child_session_id") or f"#{index}"
            rows.append([
                _clip(_scrub(worker_id, force=True), 12),
                _scrub(worker.get("role") or NA, limit=12, force=True),
                _scrub(worker.get("status") or NA, limit=10, force=True),
                fmt_duration(worker.get("duration_s")),
                fmt_duration(worker.get("queue_wait_s")),
                fmt_duration(worker.get("startup_overhead_s")),
                fmt_count(worker.get("api_calls")),
                fmt_count(worker.get("tool_calls")),
                fmt_cost({
                    "display_usd": worker.get("estimated_cost_usd") or worker.get("actual_cost_usd"),
                    "status": worker.get("cost_status") or ("estimated" if worker.get("estimated_cost_usd") else "unknown"),
                }),
            ])
        lines.extend(render_table(
            [_Column("Worker", align="left"), _Column("Role", align="left"),
             _Column("Status", align="left"), _Column("Dur"), _Column("Queue", optional=True),
             _Column("Startup", optional=True), _Column("API", optional=True),
             _Column("Tools", optional=True), _Column("Cost", align="left", limit=20)],
            rows, width,
        ))
        # A budget-exhausted child reports status "completed" but its answer is truncated;
        # name that explicitly so a status-only reader cannot mistake it for a finished task.
        for index, worker in enumerate(workers, start=1):
            worker_id = worker.get("subagent_id") or worker.get("child_session_id") or f"#{index}"
            exit_reason = str(worker.get("exit_reason") or "")
            if worker.get("truncated") or exit_reason == "max_iterations":
                reason = exit_reason or "max_iterations"
                lines.extend(_wrap_prose(
                    f"{_scrub(worker_id, force=True)}: [truncated: {_scrub(reason, limit=40, force=True)}]",
                    width, indent=2,
                ))
            error = worker.get("error")
            if error:
                lines.extend(_wrap_prose(
                    f"{_scrub(worker_id, force=True)} error: {_scrub(error, force=True)}",
                    width, indent=2,
                ))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# /stats debug
# ---------------------------------------------------------------------------

def _render_debug(payload: dict[str, Any], width: int) -> str:
    debug = _d(payload.get("debug"))
    summary = _d(debug.get("summary"))
    lines = _header("Request and error diagnostics", width)
    lines.append(
        f"  requests {fmt_count(summary.get('requests'))}"
        f"  retries {fmt_count(summary.get('retries'))}"
        f"  reconnects {fmt_count(summary.get('reconnects'))}"
        f"  stalls {fmt_count(summary.get('stalls'))}"
        f"  timeouts {fmt_count(summary.get('timeouts'))}"
        f"  cancellations {fmt_count(summary.get('cancellations'))}"
        f"  errors {fmt_count(summary.get('errors'))}"
        f"  partial {fmt_count(summary.get('partial_streams'))}"
    )

    requests = [row for row in _seq(debug.get("requests")) if isinstance(row, dict)]
    shown_requests = requests[-15:]
    if shown_requests:
        lines.append("")
        lines.append(f"Recent requests (last {len(shown_requests)} of {len(requests)})")
        rows = []
        for request in shown_requests:
            rows.append([
                fmt_clock(request.get("started_at_utc")),
                _scrub(request.get("role") or NA, limit=10),
                _scrub(request.get("model") or NA, limit=18),
                _scrub(request.get("status") or NA, limit=12),
                fmt_count(request.get("http_status")),
                fmt_duration(request.get("latency_s")),
                fmt_duration(request.get("ttfc_s")),
                fmt_duration(request.get("ttft_s")),
                fmt_count(request.get("stall_count")),
                fmt_count(request.get("chunk_count")),
            ])
        lines.extend(render_table(
            [_Column("Time", align="left", optional=True), _Column("Role", align="left"),
             _Column("Model", align="left"), _Column("Status", align="left"),
             _Column("HTTP", optional=True), _Column("Latency"), _Column("TTFC"),
             _Column("TTFT", optional=True), _Column("Stall", optional=True),
             _Column("Chunks", optional=True)],
            rows, width,
        ))
        errors = [
            request for request in shown_requests
            if request.get("error") or request.get("error_type")
        ]
        for request in errors:
            detail = _scrub(request.get("error") or request.get("error_type"), force=True)
            lines.extend(_wrap_prose(
                f"{_scrub(request.get('role') or 'request', limit=10)} "
                f"{_scrub(request.get('model') or NA, limit=18)}: {detail}", width, indent=4,
            ))

    events = [row for row in _seq(debug.get("events")) if isinstance(row, dict)]
    shown_events = events[-20:]
    if shown_events:
        lines.append("")
        lines.append(f"Events (last {len(shown_events)} of {len(events)})")
        rows = []
        for event in shown_events:
            rows.append([
                fmt_clock(event.get("timestamp_utc")),
                _scrub(event.get("kind") or NA, limit=14),
                _scrub(event.get("model") or "-", limit=16),
                fmt_count(event.get("attempt")),
                fmt_count(event.get("http_status")),
                fmt_duration(event.get("duration_s")),
                _scrub(event.get("message") or event.get("reason") or "", limit=60, force=True),
            ])
        lines.extend(render_table(
            [_Column("Time", align="left"), _Column("Kind", align="left"),
             _Column("Model", align="left", optional=True), _Column("Try", optional=True),
             _Column("HTTP", optional=True), _Column("Dur"), _Column("Message", align="left", limit=60)],
            rows, width,
        ))
    if not requests and not events:
        lines.append("")
        lines.append("  no request telemetry recorded for this session")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_RENDERERS = {
    "": _render_summary,
    "last": _render_last,
    "tokens": _render_tokens,
    "tools": _render_tools,
    "models": _render_models,
    "children": _render_children,
    "debug": _render_debug,
}


def render_stats(payload: dict[str, Any], subcommand: str = "", *, width: int | None = None) -> str:
    """Render one ``/stats`` view as plain text (``json`` returns machine-readable JSON).

    ``subcommand`` is the bare view name (``""``, ``"last"``, ``"tokens"`` ...);
    an unknown value returns a usage line instead of raising. ``width`` defaults
    to the live terminal width (100 columns when there is no tty) and is clamped
    to a readable range so a 50-column pane stacks cleanly.
    """
    data = payload if isinstance(payload, dict) else {}
    view = (subcommand or "").strip().lower().lstrip("/")
    if view.startswith("stats "):  # tolerate "/stats tokens" being passed through
        view = view.split(None, 1)[1].strip()

    if view == "json":
        try:
            return json.dumps(data, indent=2, ensure_ascii=False)
        except (TypeError, ValueError):
            return json.dumps(data, indent=2, ensure_ascii=False, default=str)

    renderer = _RENDERERS.get(view)
    if renderer is None:
        return f"Unknown stats view '{view}'.\nUsage: {STATS_USAGE}"

    resolved = _resolve_width(width)
    text = _fit_lines(renderer(data, resolved), resolved)
    note = _payload_note(data)
    if note:
        text = note + "\n\n" + text
    return text.rstrip("\n")


def stats_usage(subcommand: str = "stats") -> str:
    """Usage line for ``/stats`` (default) or the ``/tokens`` alias."""
    return _TOKENS_USAGE if subcommand == "tokens" else STATS_USAGE
