"""Shared contract and pure deterministic math primitives for Hermes CLI session observability (/stats, /tokens).

Owned by the coordinator. Stdlib-only, Python 3.11+ compatible, zero side effects, zero I/O.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone, UTC
from typing import Any

STATS_SCHEMA_VERSION = "hermes.cli_stats.v1"

STATS_SUBCOMMANDS: tuple[str, ...] = (
    "last",
    "tokens",
    "tools",
    "models",
    "children",
    "debug",
    "json",
)

# Bounded retention caps for in-memory session telemetry (prevents unbounded memory growth).
MAX_TURN_RECORDS = 128
MAX_REQUEST_RECORDS = 512
MAX_TOOL_RECORDS = 1024
MAX_CHILD_RECORDS = 256
MAX_COMPRESSION_RECORDS = 128
MAX_DEBUG_EVENTS = 256

# Inter-chunk gap >= 2.0s during an active stream counts as a streaming stall.
DEFAULT_STALL_THRESHOLD_S = 2.0


def utc_iso(epoch_s: float | None) -> str | None:
    """Format a Unix epoch timestamp (seconds) as ISO-8601 UTC ('...Z'), or None if unavailable."""
    if epoch_s is None or isinstance(epoch_s, bool):
        return None
    try:
        val = float(epoch_s)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val <= 0:
        return None
    return datetime.fromtimestamp(val, tz=UTC).isoformat().replace("+00:00", "Z")


def normalize_intervals(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Filter and clamp monotonic (start_s, end_s) intervals; drops invalid/NaN pairs."""
    cleaned: list[tuple[float, float]] = []
    for item in intervals:
        if not item or len(item) != 2:
            continue
        start_raw, end_raw = item
        if start_raw is None or end_raw is None or isinstance(start_raw, bool) or isinstance(end_raw, bool):
            continue
        try:
            s = float(start_raw)
            e = float(end_raw)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(s) and math.isfinite(e)):
            continue
        e = max(e, s)
        cleaned.append((s, e))
    return cleaned


def merge_intervals(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or contiguous [start_s, end_s] monotonic intervals."""
    cleaned = sorted(normalize_intervals(intervals), key=lambda pair: (pair[0], pair[1]))
    if not cleaned:
        return []
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def union_duration(intervals: Iterable[tuple[float, float]]) -> float:
    """Non-overlapping critical-path / elapsed wall duration across intervals."""
    return sum(e - s for s, e in merge_intervals(intervals))


def aggregate_duration(intervals: Iterable[tuple[float, float]]) -> float:
    """Sum of individual interval durations (may exceed wall time under concurrency)."""
    return sum(e - s for s, e in normalize_intervals(intervals))


def clip_intervals(
    intervals: Iterable[tuple[float, float]], window_start: float, window_end: float
) -> list[tuple[float, float]]:
    """Intersect intervals with [window_start, window_end]."""
    if window_end <= window_start:
        return []
    out: list[tuple[float, float]] = []
    for s, e in normalize_intervals(intervals):
        cs = max(s, window_start)
        ce = min(e, window_end)
        if ce > cs:
            out.append((cs, ce))
    return out


def peak_concurrency(intervals: Iterable[tuple[float, float]]) -> int:
    """Maximum number of simultaneously active intervals (sweep-line; end processed before start at ties)."""
    events: list[tuple[float, int]] = []
    for s, e in normalize_intervals(intervals):
        if e > s:
            events.append((s, 1))
            events.append((e, -1))
        else:
            # Zero-length instantaneous event still counts as concurrency >= 1 if no positive intervals overlap.
            events.append((s, 0))
    if not events:
        return 0
    # At identical timestamp: close (-1) before open (+1) so back-to-back sequential tasks have peak=1.
    events.sort(key=lambda ev: (ev[0], ev[1]))
    active = 0
    peak = 0
    saw_instant = False
    for _, delta in events:
        if delta == 0:
            saw_instant = True
            continue
        active += delta
        peak = max(peak, active)
    return max(peak, 1 if saw_instant else 0)


def concurrency_factor(agg_s: float, wall_s: float) -> float | None:
    """Effective parallelism ratio (aggregate / non-overlapping wall), or None when wall_s <= 0."""
    if wall_s <= 0 or not math.isfinite(agg_s) or not math.isfinite(wall_s):
        return None
    return agg_s / wall_s


def percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Deterministic linear-interpolated percentile (q in [0.0, 1.0]) on non-empty sorted values."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def compute_distribution(samples: Sequence[float] | None) -> dict[str, int | float] | None:
    """Compute {count, min, p50, p95, max, sum} for finite non-negative samples, or None if empty."""
    if not samples:
        return None
    vals: list[float] = []
    for x in samples:
        if x is None or isinstance(x, bool):
            continue
        try:
            fx = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fx) and fx >= 0.0:
            vals.append(fx)
    if not vals:
        return None
    vals.sort()
    return {
        "count": len(vals),
        "min": vals[0],
        "p50": percentile_linear(vals, 0.50),
        "p95": percentile_linear(vals, 0.95),
        "max": vals[-1],
        "sum": sum(vals),
    }


def build_token_bucket(
    *,
    api_calls: int = 0,
    uncached_input_tokens: int | None = 0,
    cache_read_tokens: int | None = 0,
    cache_write_tokens: int | None = 0,
    output_tokens: int | None = 0,
    reasoning_tokens: int | None = 0,
    available: bool = True,
) -> dict[str, Any]:
    """Build normalized token bucket adhering to Hermes CanonicalUsage invariants.

    Hermes invariant (see ``agent/usage_pricing.py::CanonicalUsage``):
      - ``uncached_input_tokens`` corresponds to stored ``input_tokens`` in ``sessions`` / ``session_model_usage``.
      - ``input_tokens`` (total prompt tokens) = ``uncached_input_tokens + cache_read_tokens + cache_write_tokens``.
      - ``output_tokens`` is normalized completion output (reasoning tokens are broken out in
        ``reasoning_tokens`` as a subset/detail and MUST NOT be added a second time to ``total_tokens``).
      - ``total_tokens`` (cumulative processed tokens) = ``input_tokens + output_tokens``.
      - When ``available`` is False (missing usage), token fields are ``None`` (never fabricated zeroes).
    """
    if not available:
        return {
            "available": False,
            "api_calls": int(api_calls or 0),
            "input_tokens": None,
            "uncached_input_tokens": None,
            "cache_read_tokens": None,
            "cache_write_tokens": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "total_tokens": None,
            "cache_hit_rate": None,
        }
    uncached = max(0, int(uncached_input_tokens or 0))
    c_read = max(0, int(cache_read_tokens or 0))
    c_write = max(0, int(cache_write_tokens or 0))
    out = max(0, int(output_tokens or 0))
    reas = None if reasoning_tokens is None else max(0, int(reasoning_tokens))
    total_in = uncached + c_read + c_write
    total = total_in + out
    hit_rate = (c_read / total_in) if total_in > 0 else None
    return {
        "available": True,
        "api_calls": max(0, int(api_calls or 0)),
        "input_tokens": total_in,
        "uncached_input_tokens": uncached,
        "cache_read_tokens": c_read,
        "cache_write_tokens": c_write,
        "output_tokens": out,
        "reasoning_tokens": reas,
        "total_tokens": total,
        "cache_hit_rate": hit_rate,
    }


def sum_token_buckets(buckets: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Sum disjoint normalized token buckets without double counting."""
    valid = [b for b in buckets if isinstance(b, dict) and b.get("available")]
    total_calls = sum(int(b.get("api_calls") or 0) for b in buckets if isinstance(b, dict))
    if not valid:
        return build_token_bucket(api_calls=total_calls, available=False)
    any_reasoning = any(b.get("reasoning_tokens") is not None for b in valid)
    return build_token_bucket(
        api_calls=total_calls,
        uncached_input_tokens=sum(int(b.get("uncached_input_tokens") or 0) for b in valid),
        cache_read_tokens=sum(int(b.get("cache_read_tokens") or 0) for b in valid),
        cache_write_tokens=sum(int(b.get("cache_write_tokens") or 0) for b in valid),
        output_tokens=sum(int(b.get("output_tokens") or 0) for b in valid),
        reasoning_tokens=(
            sum(int(b.get("reasoning_tokens") or 0) for b in valid if b.get("reasoning_tokens") is not None)
            if any_reasoning
            else 0
        ),
        available=True,
    )
