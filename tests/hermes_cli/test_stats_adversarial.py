"""Deterministic adversarial tests for Hermes CLI session observability (/stats, /tokens).

Two layers live in this file on purpose:

* **Contract layer** -- pure math, token normalization, and redaction primitives from
  ``hermes_cli.stats_contract``, ``agent.usage_pricing`` and ``agent.redact``.  These run (and must
  pass) in the isolated *wt-tests* worktree before Packages 1-3 are merged.
* **Integration layer** -- end-to-end ``agent.session_telemetry`` + ``hermes_cli.stats_collector`` +
  ``hermes_cli.stats_render`` tests.  Each one starts by calling ``_require_integration`` (the only
  guard used: ``pytest.importorskip`` per module).  While the sibling packages are still in their own
  worktrees the integration tests skip cleanly; once the coordinator merges Packages 1-3 into
  ``feat/cli-session-stats`` every test here executes with no skips.

The suite is deliberately adversarial about the two failure modes that matter for this feature:

1. **Conflating aggregate child execution with elapsed wall time** (3 x 10s concurrent children are
   30s of child execution but 10s of wall time, never 30s of session/turn elapsed).
2. **Leaking secrets / raw prompts / tool payloads** into ``/stats debug`` or ``/stats json``, even
   when ``HERMES_REDACT_SECRETS=false``.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import socket
import sqlite3
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import redact as redact_mod
from agent.redact import redact_sensitive_text
from agent.usage_pricing import normalize_usage

from hermes_cli.stats_contract import (
    DEFAULT_STALL_THRESHOLD_S,
    MAX_CHILD_RECORDS,
    MAX_DEBUG_EVENTS,
    MAX_REQUEST_RECORDS,
    MAX_TOOL_RECORDS,
    MAX_TURN_RECORDS,
    STATS_SCHEMA_VERSION,
    STATS_SUBCOMMANDS,
    aggregate_duration,
    build_token_bucket,
    clip_intervals,
    compute_distribution,
    concurrency_factor,
    merge_intervals,
    normalize_intervals,
    peak_concurrency,
    percentile_linear,
    sum_token_buckets,
    union_duration,
    utc_iso,
)

# ---------------------------------------------------------------------------
# Deterministic constants
# ---------------------------------------------------------------------------

BASE_MONO = 1_000.0
BASE_UTC = 1_700_000_000.0  # 2023-11-14T22:13:20Z
SESSION_ID = "sess-adversarial"

# Assembled at runtime so repository tooling that redacts credential shapes on read/write never
# rewrites the fixtures themselves.  These are fake, non-functional credentials.
SK_KEY = "sk-" + "proj-" + "AbCdEf0123456789GhIjKlMnOpQrStUvWx"
# Assembled from sub-threshold fragments at runtime: repository tooling that redacts credential
# shapes on read/write must never rewrite the fixture source itself.
_JWT_HEADER = "ey" + "JhbGciOiJIUzI1NiJ9"
_JWT_PAYLOAD = "ey" + "JzdWIiOiIxMjM0NTY3ODkwIn0"
_JWT_SIGNATURE = "dozjgNry" + "P4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
JWT = _JWT_HEADER + "." + _JWT_PAYLOAD + "." + _JWT_SIGNATURE
BASIC_PAIR = base64.b64encode(b"admin:hunter2").decode("ascii")
BASIC_HEADER = "Authorization: Basic " + BASIC_PAIR
URL_WITH_CREDS = (
    "https://" + "admin" + ":" + "hunter2" + "@api.example.com/v1?api_key=" + "sec_12345"
)
RAW_PROMPT_SENTINEL = "TOP_SECRET_USER_PROMPT_DO_NOT_LEAK"
TOOL_PAYLOAD_SENTINEL = "PRIVATE_TOOL_PAYLOAD_999"

SECRET_SUBSTRINGS = (
    SK_KEY,
    JWT,
    BASIC_PAIR,
    "hunter2",
    "sec_12345",
)
SENTINEL_SUBSTRINGS = (RAW_PROMPT_SENTINEL, TOOL_PAYLOAD_SENTINEL)


# ---------------------------------------------------------------------------
# Layer A: contract math (runs today, no sibling packages required)
# ---------------------------------------------------------------------------


class TestContractConstants:
    def test_schema_version_and_subcommands(self):
        assert STATS_SCHEMA_VERSION == "hermes.cli_stats.v1"
        assert STATS_SUBCOMMANDS == (
            "last",
            "tokens",
            "tools",
            "models",
            "children",
            "debug",
            "json",
        )
        assert DEFAULT_STALL_THRESHOLD_S == 2.0

    def test_bounded_record_caps_are_positive(self):
        for cap in (
            MAX_TURN_RECORDS,
            MAX_REQUEST_RECORDS,
            MAX_TOOL_RECORDS,
            MAX_CHILD_RECORDS,
            MAX_DEBUG_EVENTS,
        ):
            assert isinstance(cap, int)
            assert cap > 0
        assert MAX_REQUEST_RECORDS >= MAX_TURN_RECORDS or MAX_REQUEST_RECORDS >= 1


class TestIntervalMath:
    def test_merge_intervals_merges_overlap_and_contiguous(self):
        assert merge_intervals([(0.0, 1.0), (0.5, 2.0), (2.0, 3.0)]) == [(0.0, 3.0)]
        assert merge_intervals([(0.0, 1.0), (5.0, 6.0)]) == [(0.0, 1.0), (5.0, 6.0)]

    def test_normalize_intervals_drops_invalid_and_clamps_reversed(self):
        assert normalize_intervals([(1.0, 2.0)]) == [(1.0, 2.0)]
        assert normalize_intervals([(5.0, 3.0)]) == [(5.0, 5.0)]
        assert normalize_intervals([None, (float("nan"), 1.0), (1.0, float("inf")), (True, False)]) == []
        assert normalize_intervals([]) == []

    def test_union_vs_aggregate_three_concurrent_children(self):
        """The canonical overlap proof: 3 x 10s concurrent => 30s aggregate, 10s wall."""
        intervals = [(100.0, 110.0), (100.0, 110.0), (100.0, 110.0)]
        assert aggregate_duration(intervals) == pytest.approx(30.0)
        assert union_duration(intervals) == pytest.approx(10.0)
        assert concurrency_factor(aggregate_duration(intervals), union_duration(intervals)) == pytest.approx(3.0)

    def test_staggered_overlap(self):
        intervals = [(0.0, 10.0), (5.0, 15.0), (20.0, 25.0)]
        assert aggregate_duration(intervals) == pytest.approx(25.0)
        assert union_duration(intervals) == pytest.approx(20.0)
        assert peak_concurrency(intervals) == 2

    def test_parallel_tool_batch(self):
        intervals = [(200.0, 202.0)] * 4
        assert aggregate_duration(intervals) == pytest.approx(8.0)
        assert union_duration(intervals) == pytest.approx(2.0)
        assert peak_concurrency(intervals) == 4
        assert concurrency_factor(8.0, 2.0) == pytest.approx(4.0)

    def test_peak_concurrency_ties_close_before_open(self):
        # Back-to-back sequential work must not look concurrent at the shared boundary.
        assert peak_concurrency([(0.0, 5.0), (5.0, 10.0)]) == 1
        assert peak_concurrency([]) == 0
        assert peak_concurrency([(3.0, 3.0)]) == 1

    def test_concurrency_factor_edge_cases(self):
        assert concurrency_factor(1.0, 0.0) is None
        assert concurrency_factor(1.0, -1.0) is None
        assert concurrency_factor(float("nan"), 1.0) is None
        assert concurrency_factor(10.0, 5.0) == pytest.approx(2.0)

    def test_clip_intervals(self):
        assert clip_intervals([(0.0, 10.0)], 2.0, 5.0) == [(2.0, 5.0)]
        assert clip_intervals([(0.0, 10.0)], 5.0, 5.0) == []
        assert clip_intervals([(0.0, 1.0), (9.0, 11.0)], 2.0, 10.0) == [(9.0, 10.0)]


class TestDistributionMath:
    def test_compute_distribution_deterministic_percentiles(self):
        dist = compute_distribution([1.0, 2.0, 3.0, 4.0])
        assert dist == {
            "count": 4,
            "min": 1.0,
            "p50": pytest.approx(2.5),
            "p95": pytest.approx(3.85),
            "max": 4.0,
            "sum": 10.0,
        }

    def test_compute_distribution_filters_non_finite_and_negative(self):
        assert compute_distribution(None) is None
        assert compute_distribution([]) is None
        assert compute_distribution([-1.0, float("nan"), float("inf"), None]) is None
        assert compute_distribution([0.0, -2.0, 2.0])["count"] == 2

    def test_percentile_linear(self):
        assert percentile_linear([10.0, 20.0], 0.5) == pytest.approx(15.0)
        assert percentile_linear([7.0], 0.95) == 7.0
        assert percentile_linear([0.0, 10.0], 0.0) == 0.0
        assert percentile_linear([0.0, 10.0], 1.0) == 10.0

    def test_utc_iso(self):
        assert utc_iso(1_700_000_000.0) == "2023-11-14T22:13:20Z"
        assert utc_iso(0) is None
        assert utc_iso(-5) is None
        assert utc_iso(None) is None
        assert utc_iso(float("nan")) is None
        assert utc_iso(True) is None


class TestTokenBuckets:
    def test_reasoning_tokens_are_not_double_counted(self):
        bucket = build_token_bucket(
            api_calls=2,
            uncached_input_tokens=100,
            cache_read_tokens=50,
            cache_write_tokens=10,
            output_tokens=200,
            reasoning_tokens=80,
        )
        assert bucket["input_tokens"] == 160
        assert bucket["output_tokens"] == 200
        assert bucket["reasoning_tokens"] == 80
        assert bucket["total_tokens"] == 360  # not 440: reasoning is a subset of output
        assert bucket["cache_hit_rate"] == pytest.approx(50 / 160)

    def test_unavailable_bucket_never_fabricates_zeroes(self):
        bucket = build_token_bucket(api_calls=3, available=False)
        assert bucket["available"] is False
        assert bucket["api_calls"] == 3
        for key in (
            "input_tokens",
            "uncached_input_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "output_tokens",
            "reasoning_tokens",
            "total_tokens",
            "cache_hit_rate",
        ):
            assert bucket[key] is None, key

    def test_sum_token_buckets_no_double_count_and_unavailable_propagation(self):
        direct = build_token_bucket(api_calls=2, uncached_input_tokens=100, output_tokens=50)
        aux = build_token_bucket(api_calls=1, uncached_input_tokens=10, output_tokens=5)
        missing = build_token_bucket(api_calls=2, available=False)
        total = sum_token_buckets([direct, aux, missing])
        assert total["available"] is True
        assert total["api_calls"] == 5
        assert total["uncached_input_tokens"] == 110
        assert total["output_tokens"] == 55
        assert total["total_tokens"] == 165

        none_total = sum_token_buckets([missing])
        assert none_total["available"] is False
        assert none_total["api_calls"] == 2
        assert none_total["total_tokens"] is None
        assert sum_token_buckets([])["total_tokens"] is None


class TestProviderNormalization:
    def test_openai_chat_prompt_and_completion_include_details(self):
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "prompt_tokens_details": {"cached_tokens": 300},
            "completion_tokens_details": {"reasoning_tokens": 80},
        }
        u = normalize_usage(usage, provider="openai", api_mode="chat_completions")
        assert u.input_tokens == 700  # prompt_tokens includes cached_tokens
        assert u.cache_read_tokens == 300
        assert u.output_tokens == 200  # completion_tokens includes reasoning_tokens
        assert u.reasoning_tokens == 80
        assert u.prompt_tokens == 1000
        assert u.total_tokens == 1200

    def test_codex_responses_input_includes_cached(self):
        usage = {
            "input_tokens": 1000,
            "output_tokens": 200,
            "input_tokens_details": {"cached_tokens": 400},
        }
        u = normalize_usage(usage, provider="openai", api_mode="codex_responses")
        assert u.input_tokens == 600
        assert u.cache_read_tokens == 400
        assert u.prompt_tokens == 1000
        assert u.output_tokens == 200

    def test_anthropic_messages_input_excludes_cache_buckets(self):
        usage = {
            "input_tokens": 500,
            "output_tokens": 100,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 50,
        }
        u = normalize_usage(usage, provider="anthropic", api_mode="anthropic_messages")
        assert u.input_tokens == 500  # already uncached on the Anthropic wire
        assert u.cache_read_tokens == 300
        assert u.cache_write_tokens == 50
        assert u.prompt_tokens == 850

    def test_deepseek_prompt_cache_hit_tokens(self):
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "prompt_cache_hit_tokens": 600,
        }
        u = normalize_usage(usage, provider="deepseek", api_mode="chat_completions")
        assert u.input_tokens == 400
        assert u.cache_read_tokens == 600
        assert u.prompt_tokens == 1000

    def test_missing_usage_is_empty_canonical_not_fabricated(self):
        u = normalize_usage(None, provider="openai", api_mode="chat_completions")
        assert u.input_tokens == 0
        assert u.output_tokens == 0
        assert u.cache_read_tokens == 0
        assert u.cache_write_tokens == 0
        assert u.reasoning_tokens == 0
        assert u.total_tokens == 0


class TestRedactionPrimitives:
    def test_openai_project_key_is_masked(self):
        out = redact_sensitive_text("key=" + SK_KEY, force=True)
        assert SK_KEY not in out
        assert out != "key=" + SK_KEY

    def test_bearer_jwt_is_masked(self):
        out = redact_sensitive_text("Authorization: Bearer " + JWT, force=True)
        assert JWT not in out
        assert out != "Authorization: Bearer " + JWT

    def test_basic_auth_is_masked(self):
        out = redact_sensitive_text(BASIC_HEADER, force=True)
        assert BASIC_PAIR not in out
        assert "hunter2" not in out

    def test_url_userinfo_and_api_key_query_are_masked(self):
        out = redact_sensitive_text(URL_WITH_CREDS, force=True, redact_url_credentials=True)
        assert "hunter2" not in out
        assert "sec_12345" not in out
        assert "api.example.com" in out
        assert "***" in out

    def test_force_is_required_when_redaction_preference_is_disabled(self, monkeypatch):
        """Documents the exact regression the stats layer must avoid: force=True, always."""
        import hermes_constants

        monkeypatch.setattr(redact_mod, "_REDACT_ENABLED", False, raising=False)
        monkeypatch.setattr(hermes_constants, "get_hermes_home_override", lambda: None, raising=False)
        assert redact_mod._redact_enabled() is False

        passthrough = redact_sensitive_text("key=" + SK_KEY, force=False)
        assert SK_KEY in passthrough  # disabled preference is fail-open by design

        forced = redact_sensitive_text("key=" + SK_KEY, force=True)
        assert SK_KEY not in forced


# ---------------------------------------------------------------------------
# Shared integration helpers (only the pytest.importorskip guard is used)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def modules():
    """Import the three sibling packages or skip this integration layer entirely."""
    telemetry = pytest.importorskip(
        "agent.session_telemetry",
        reason="Package 1 (agent.session_telemetry) not merged into this worktree yet",
    )
    collector = pytest.importorskip(
        "hermes_cli.stats_collector",
        reason="Package 2 (hermes_cli.stats_collector) not merged into this worktree yet",
    )
    render = pytest.importorskip(
        "hermes_cli.stats_render",
        reason="Package 3 (hermes_cli.stats_render) not merged into this worktree yet",
    )
    for mod, attr in ((collector, "collect_session_stats"), (render, "render_stats")):
        if not callable(getattr(mod, attr, None)):
            pytest.fail(f"{mod.__name__}.{attr} is missing or not callable")
    return SimpleNamespace(telemetry=telemetry, collector=collector, render=render)


def collect(modules, session_id=None, **kwargs):
    return modules.collector.collect_session_stats(session_id, **kwargs)


def render(modules, payload, subcommand=""):
    return modules.render.render_stats(payload, subcommand)


class FakeTelemetry:
    """Minimal duck-typed recorder: the collector contract only requires ``snapshot()``."""

    def __init__(self, snapshot):
        self._snapshot = snapshot

    def snapshot(self, **kwargs):
        return copy.deepcopy(self._snapshot)


class FakeAgent:
    def __init__(self, *, session_id=SESSION_ID, snapshot=None, history=None):
        self.session_id = session_id
        self.model = "gpt-5"
        self.provider = "openai"
        self.billing_mode = "api"
        self.context_length = 200_000
        self.token_count = 1_234
        self.conversation_history = history if history is not None else [
            {"role": "system", "content": "you are a test"},
            {"role": "user", "content": RAW_PROMPT_SENTINEL},
            {"role": "assistant", "content": "ack"},
        ]
        self._session_telemetry = FakeTelemetry(snapshot) if snapshot is not None else None


def empty_snapshot(*, started_mono=BASE_MONO, started_utc=BASE_UTC):
    return {
        "session_started_mono": started_mono,
        "session_started_utc": started_utc,
        "stall_threshold_s": DEFAULT_STALL_THRESHOLD_S,
        "active_turn": None,
        "turns": [],
        "requests": [],
        "tools": [],
        "compressions": [],
        "children": [],
        "debug_events": [],
    }


def make_turn(
    *,
    turn_id="turn-1",
    session_id=SESSION_ID,
    start=BASE_MONO,
    end=BASE_MONO + 10.0,
    status="completed",
    tokens=None,
    **over,
):
    duration = max(0.0, end - start)
    turn = {
        "turn_id": turn_id,
        "task_id": "task-1",
        "session_id": session_id,
        "status": status,
        "exit_reason": None,
        "started_at_utc": BASE_UTC + (start - BASE_MONO),
        "ended_at_utc": BASE_UTC + (end - BASE_MONO),
        "start_mono": start,
        "end_mono": end,
        "duration_s": duration,
        "llm_intervals": [],
        "tool_intervals": [],
        "compression_intervals": [],
        "delegation_intervals": [],
        "backoff_intervals": [],
        "llm_wall_s": 0.0,
        "tool_wall_s": 0.0,
        "tool_aggregate_s": 0.0,
        "compression_wall_s": 0.0,
        "delegation_wall_s": 0.0,
        "backoff_wall_s": 0.0,
        "runtime_overhead_s": 0.0,
        "api_calls": 0,
        "retries": 0,
        "reconnects": 0,
        "stalls": 0,
        "tool_calls": 0,
        "tool_failures": 0,
        "ttfc_s": None,
        "ttft_s": None,
        "generation_s": None,
        "output_tok_per_s": None,
        "tokens": tokens or build_token_bucket(),
        "error": None,
    }
    turn.update(over)
    return turn


def make_request(
    *,
    request_id,
    turn_id="turn-1",
    start=BASE_MONO,
    latency=1.0,
    status="ok",
    role="direct",
    attempt=1,
    streaming=True,
    ttfc=0.2,
    ttft=0.4,
    generation=0.5,
    usage_available=True,
    uncached=100,
    cache_read=0,
    cache_write=0,
    output=50,
    reasoning=0,
    error=None,
    **over,
):
    req = {
        "request_id": request_id,
        "turn_id": turn_id,
        "session_id": SESSION_ID,
        "role": role,
        "task": "",
        "model": "gpt-5",
        "provider": "openai",
        "api_mode": "chat_completions",
        "streaming": streaming,
        "attempt": attempt,
        "started_at_utc": BASE_UTC + (start - BASE_MONO),
        "ended_at_utc": BASE_UTC + (start - BASE_MONO) + latency,
        "start_mono": start,
        "first_chunk_mono": None if ttfc is None else start + ttfc,
        "first_content_mono": None if ttft is None else start + ttft,
        "end_mono": start + latency,
        "latency_s": latency,
        "ttfc_s": ttfc,
        "ttft_s": ttft,
        "generation_s": generation,
        "chunk_count": 10,
        "stall_count": 0,
        "max_inter_chunk_gap_s": 0.05,
        "inter_chunk_gaps_s": [0.05],
        "status": status,
        "http_status": 200 if status in {"ok", "partial_stream"} else None,
        "finish_reason": "stop" if status == "ok" else None,
        "usage_available": usage_available,
        "uncached_input_tokens": uncached if usage_available else None,
        "cache_read_tokens": cache_read if usage_available else None,
        "cache_write_tokens": cache_write if usage_available else None,
        "output_tokens": output if usage_available else None,
        "reasoning_tokens": reasoning if usage_available else None,
        "error_type": None if status == "ok" else status,
        "error": error,
    }
    req.update(over)
    return req


def make_tool(
    *,
    tool_call_id,
    turn_id="turn-1",
    name="terminal",
    start=BASE_MONO,
    duration=1.0,
    is_error=False,
    status=None,
    **over,
):
    tool = {
        "tool_call_id": tool_call_id,
        "turn_id": turn_id,
        "tool_name": name,
        "started_at_utc": BASE_UTC + (start - BASE_MONO),
        "ended_at_utc": BASE_UTC + (start - BASE_MONO) + duration,
        "start_mono": start,
        "end_mono": start + duration,
        "duration_s": duration,
        "status": status or ("error" if is_error else "ok"),
        "is_error": is_error,
    }
    tool.update(over)
    return tool


def make_child(
    *,
    subagent_id,
    start,
    end,
    batch_id=None,
    task_index=0,
    role="leaf",
    depth=1,
    status="completed",
    api_calls=1,
    tool_calls=0,
    tokens=None,
    estimated_cost=0.03,
    dispatched=None,
    first_llm=None,
    **over,
):
    duration = max(0.0, end - start)
    dispatch = start if dispatched is None else dispatched
    child = {
        "subagent_id": subagent_id,
        "child_session_id": f"child-{subagent_id}",
        "parent_session_id": SESSION_ID,
        "batch_id": batch_id,
        "task_index": task_index,
        "role": role,
        "depth": depth,
        "model": "gpt-5",
        "provider": "openai",
        "status": status,
        "dispatched_at_utc": BASE_UTC + (dispatch - BASE_MONO),
        "started_at_utc": BASE_UTC + (start - BASE_MONO),
        "ended_at_utc": BASE_UTC + (end - BASE_MONO),
        "dispatch_mono": dispatch,
        "start_mono": start,
        "first_llm_mono": start + 0.05 if first_llm is None else first_llm,
        "end_mono": end,
        "queue_wait_s": max(0.0, start - dispatch),
        "startup_overhead_s": 0.05,
        "duration_s": duration,
        "api_calls": api_calls,
        "tool_calls": tool_calls,
        "tokens": tokens or build_token_bucket(uncached_input_tokens=100, output_tokens=50),
        "estimated_cost_usd": estimated_cost,
        "actual_cost_usd": None,
        "cost_status": "estimated",
        "error": None,
    }
    child.update(over)
    return child


# --- SQLite fixtures -------------------------------------------------------

_SESSION_DDL = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    model TEXT,
    model_config TEXT,
    parent_session_id TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    end_reason TEXT,
    title TEXT,
    billing_provider TEXT,
    billing_base_url TEXT,
    billing_mode TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_write_tokens INTEGER,
    reasoning_tokens INTEGER,
    api_call_count INTEGER,
    message_count INTEGER,
    tool_call_count INTEGER,
    estimated_cost_usd REAL,
    actual_cost_usd REAL,
    cost_status TEXT,
    cost_source TEXT,
    pricing_version TEXT,
    last_activity_at REAL,
    profile_name TEXT
);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT,
    tool_name TEXT,
    timestamp REAL NOT NULL,
    token_count INTEGER
);
CREATE TABLE session_model_usage (
    session_id TEXT NOT NULL,
    model TEXT NOT NULL,
    billing_provider TEXT NOT NULL DEFAULT '',
    billing_base_url TEXT NOT NULL DEFAULT '',
    billing_mode TEXT NOT NULL DEFAULT '',
    task TEXT NOT NULL DEFAULT '',
    api_call_count INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0,
    actual_cost_usd REAL NOT NULL DEFAULT 0,
    cost_status TEXT,
    cost_source TEXT,
    first_seen REAL,
    last_seen REAL,
    PRIMARY KEY (session_id, model, billing_provider, billing_base_url, billing_mode, task)
);
CREATE TABLE async_delegations (
    delegation_id TEXT PRIMARY KEY,
    origin_session TEXT NOT NULL,
    origin_ui_session_id TEXT NOT NULL DEFAULT '',
    parent_session_id TEXT,
    state TEXT NOT NULL,
    dispatched_at REAL NOT NULL,
    completed_at REAL,
    updated_at REAL NOT NULL,
    event_json TEXT,
    result_json TEXT,
    delivery_state TEXT NOT NULL DEFAULT 'pending',
    delivery_attempts INTEGER NOT NULL DEFAULT 0,
    delivered_at REAL,
    owner_pid INTEGER,
    owner_started_at INTEGER,
    task_json TEXT,
    owner_execution_id TEXT,
    delivery_claim TEXT,
    delivery_claimed_at REAL,
    origin_session_id TEXT NOT NULL DEFAULT ''
);
"""

_LEGACY_DDL = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    model TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_write_tokens INTEGER,
    message_count INTEGER,
    tool_call_count INTEGER,
    title TEXT,
    billing_provider TEXT,
    billing_mode TEXT,
    estimated_cost_usd REAL,
    cost_status TEXT
);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT,
    timestamp REAL NOT NULL,
    token_count INTEGER
);
"""


def session_row(session_id, *, parent=None, model_config=None, source="cli", **over):
    row = {
        "id": session_id,
        "source": source,
        "model": "gpt-5",
        "model_config": json.dumps(model_config) if model_config is not None else None,
        "parent_session_id": parent,
        "started_at": BASE_UTC,
        "ended_at": BASE_UTC + 10.0,
        "end_reason": "completed",
        "title": f"title-{session_id}",
        "billing_provider": "openai",
        "billing_base_url": "",
        "billing_mode": "api",
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
        "api_call_count": 0,
        "message_count": 0,
        "tool_call_count": 0,
        "estimated_cost_usd": None,
        "actual_cost_usd": None,
        "cost_status": "estimated",
        "cost_source": "provider_models_api",
        "pricing_version": "test-v1",
        "last_activity_at": BASE_UTC + 10.0,
        "profile_name": "default",
    }
    row.update(over)
    return row


def usage_row(
    session_id,
    model="gpt-5",
    *,
    provider="openai",
    task="",
    api=1,
    inp=0,
    out=0,
    cache_read=0,
    cache_write=0,
    reasoning=0,
    estimated=0.0,
    actual=None,
    status="estimated",
    source="provider_models_api",
    base_url="",
    billing_mode="api",
):
    return {
        "session_id": session_id,
        "model": model,
        "billing_provider": provider,
        "billing_base_url": base_url,
        "billing_mode": billing_mode,
        "task": task,
        "api_call_count": api,
        "input_tokens": inp,
        "output_tokens": out,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "reasoning_tokens": reasoning,
        "estimated_cost_usd": estimated if estimated is not None else 0,
        "actual_cost_usd": actual if actual is not None else 0,
        "cost_status": status,
        "cost_source": source,
        "first_seen": BASE_UTC,
        "last_seen": BASE_UTC + 10.0,
    }


def message_row(session_id, role, content, *, tool_name=None, ts=BASE_UTC):
    row = {
        "session_id": session_id,
        "role": role,
        "content": content,
        "timestamp": ts,
        "token_count": 10,
    }
    if tool_name is not None:
        row["tool_name"] = tool_name
    return row


_NO_REASONING_DDL = _SESSION_DDL.replace("    reasoning_tokens INTEGER,\n", "").replace(
    "    reasoning_tokens INTEGER NOT NULL DEFAULT 0,\n", ""
)


def _insert_rows(con, table, rows):
    """Insert dict rows using only columns the fixture schema actually has (legacy tolerance)."""
    columns_in_table = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
    for row in rows:
        columns = [c for c in row if c in columns_in_table]
        placeholders = ", ".join("?" for _ in columns)
        con.execute(
            f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
            [row[c] for c in columns],
        )


def build_state_db(
    path: Path,
    *,
    sessions,
    model_usage=(),
    messages=(),
    delegations=(),
    legacy=False,
    no_reasoning=False,
):
    con = sqlite3.connect(str(path))
    try:
        if legacy:
            con.executescript(_LEGACY_DDL)
        elif no_reasoning:
            con.executescript(_NO_REASONING_DDL)
        else:
            con.executescript(_SESSION_DDL)
        _insert_rows(con, "sessions", sessions)
        if not legacy:
            _insert_rows(con, "session_model_usage", model_usage)
        _insert_rows(con, "messages", messages)
        if not legacy:
            _insert_rows(con, "async_delegations", delegations)
        con.commit()
    finally:
        con.close()
    return path


def assert_payload_shape(payload):
    assert isinstance(payload, dict)
    assert payload.get("schema_version") == STATS_SCHEMA_VERSION
    generated = payload.get("generated_at_utc")
    assert isinstance(generated, str)
    parsed = datetime.fromisoformat(generated)
    offset = parsed.utcoffset()
    assert offset is not None and offset.total_seconds() == 0
    for key in (
        "session",
        "timings",
        "tokens",
        "tools",
        "models",
        "children",
        "debug",
    ):
        assert isinstance(payload.get(key), dict), key
    assert "last_turn" in payload
    # Deterministic machine-readable payload: no NaN/Infinity leaking into /stats json.
    json.dumps(payload, allow_nan=False)


def assert_bucket(bucket, *, uncached, cache_read, cache_write, output, total, api_calls=None):
    assert bucket["available"] is True
    assert bucket["uncached_input_tokens"] == uncached
    assert bucket["cache_read_tokens"] == cache_read
    assert bucket["cache_write_tokens"] == cache_write
    assert bucket["input_tokens"] == uncached + cache_read + cache_write
    assert bucket["output_tokens"] == output
    assert bucket["total_tokens"] == total
    if api_calls is not None:
        assert bucket["api_calls"] == api_calls


def assert_no_secret_or_sentinel(text, *, where):
    for secret in SECRET_SUBSTRINGS:
        assert secret not in text, f"secret leaked into {where}"
    for sentinel in SENTINEL_SUBSTRINGS:
        assert sentinel not in text, f"raw prompt/tool payload leaked into {where}"


# ---------------------------------------------------------------------------
# Layer B: integration -- overlapping execution proof
# ---------------------------------------------------------------------------


def test_three_concurrent_children_are_30s_aggregate_and_10s_wall(modules, tmp_path):
    db = build_state_db(
        tmp_path / "state.db",
        sessions=[session_row(SESSION_ID, ended_at=BASE_UTC + 10.0)],
    )
    snap = empty_snapshot()
    snap["turns"] = [make_turn(start=BASE_MONO, end=BASE_MONO + 10.0)]
    snap["children"] = [
        make_child(subagent_id=f"c{i}", start=BASE_MONO, end=BASE_MONO + 10.0, task_index=i)
        for i in range(3)
    ]
    agent = FakeAgent(snapshot=snap)
    payload = collect(
        modules,
        SESSION_ID,
        agent=agent,
        db_path=db,
        now_utc=BASE_UTC + 10.0,
        now_mono=BASE_MONO + 10.0,
    )
    assert_payload_shape(payload)

    children = payload["children"]
    assert children["total_children"] == 3
    assert children["aggregate_execution_s"] == pytest.approx(30.0)
    assert children["wall_time_s"] == pytest.approx(10.0)
    assert children["peak_concurrency"] == 3
    assert children["effective_parallelism"] == pytest.approx(3.0)
    assert children["outcomes"]["completed"] == 3
    assert children["time_to_first_delegation_s"] == pytest.approx(0.0)

    # The elapsed session/turn view must never inherit aggregate child execution.
    session = payload["session"]
    assert session["active_wall_s"] == pytest.approx(10.0)
    assert session["active_wall_s"] != pytest.approx(30.0)
    assert payload["last_turn"] is not None
    assert payload["last_turn"]["duration_s"] == pytest.approx(10.0)
    assert payload["last_turn"]["duration_s"] != pytest.approx(30.0)
    turn_dist = payload["timings"]["turn_duration"]
    assert turn_dist is not None
    assert turn_dist["max"] == pytest.approx(10.0)
    assert turn_dist["p50"] != pytest.approx(30.0)


def test_staggered_child_overlap(modules, tmp_path):
    db = build_state_db(
        tmp_path / "state.db",
        sessions=[session_row(SESSION_ID, ended_at=BASE_UTC + 25.0)],
    )
    snap = empty_snapshot()
    snap["turns"] = [make_turn(start=BASE_MONO, end=BASE_MONO + 25.0)]
    snap["children"] = [
        make_child(subagent_id="s1", start=BASE_MONO, end=BASE_MONO + 10.0, dispatched=BASE_MONO),
        make_child(subagent_id="s2", start=BASE_MONO + 5.0, end=BASE_MONO + 15.0, dispatched=BASE_MONO + 5.0),
        make_child(subagent_id="s3", start=BASE_MONO + 20.0, end=BASE_MONO + 25.0, dispatched=BASE_MONO + 20.0),
    ]
    payload = collect(
        modules,
        SESSION_ID,
        agent=FakeAgent(snapshot=snap),
        db_path=db,
        now_utc=BASE_UTC + 25.0,
        now_mono=BASE_MONO + 25.0,
    )
    assert_payload_shape(payload)
    children = payload["children"]
    assert children["aggregate_execution_s"] == pytest.approx(25.0)
    assert children["wall_time_s"] == pytest.approx(20.0)
    assert children["peak_concurrency"] == 2
    assert children["effective_parallelism"] == pytest.approx(1.25)
    assert children["wall_time_s"] != pytest.approx(25.0)
    assert children["time_to_first_delegation_s"] == pytest.approx(0.0)


def test_delayed_coordinator_fanout_time_to_first_delegation(modules, tmp_path):
    """Coordinator works alone for 4s before delegating: time to first delegation is 4.0s."""
    db = build_state_db(
        tmp_path / "state.db",
        sessions=[session_row(SESSION_ID, ended_at=BASE_UTC + 29.0)],
    )
    snap = empty_snapshot()
    snap["turns"] = [make_turn(start=BASE_MONO, end=BASE_MONO + 29.0)]
    snap["children"] = [
        make_child(subagent_id="d1", start=BASE_MONO + 4.0, end=BASE_MONO + 14.0, dispatched=BASE_MONO + 4.0),
        make_child(subagent_id="d2", start=BASE_MONO + 9.0, end=BASE_MONO + 19.0, dispatched=BASE_MONO + 4.0),
        make_child(subagent_id="d3", start=BASE_MONO + 24.0, end=BASE_MONO + 29.0, dispatched=BASE_MONO + 23.0),
    ]
    payload = collect(
        modules,
        SESSION_ID,
        agent=FakeAgent(snapshot=snap),
        db_path=db,
        now_utc=BASE_UTC + 29.0,
        now_mono=BASE_MONO + 29.0,
    )
    assert_payload_shape(payload)
    children = payload["children"]
    assert children["time_to_first_delegation_s"] == pytest.approx(4.0)
    assert children["aggregate_execution_s"] == pytest.approx(25.0)
    assert children["wall_time_s"] == pytest.approx(20.0)
    assert children["peak_concurrency"] == 2
    # The coordinator's own pre-fan-out work is still part of elapsed wall time, not child execution.
    assert payload["session"]["active_wall_s"] == pytest.approx(29.0)
    assert payload["session"]["active_wall_s"] != pytest.approx(25.0)


def test_zero_delegation_time_to_first_delegation_is_none(modules, tmp_path):
    db = build_state_db(
        tmp_path / "state.db",
        sessions=[session_row(SESSION_ID, ended_at=BASE_UTC + 5.0)],
    )
    snap = empty_snapshot()
    snap["turns"] = [make_turn(start=BASE_MONO, end=BASE_MONO + 5.0)]
    snap["children"] = []
    payload = collect(
        modules,
        SESSION_ID,
        agent=FakeAgent(snapshot=snap),
        db_path=db,
        now_utc=BASE_UTC + 5.0,
        now_mono=BASE_MONO + 5.0,
    )
    assert_payload_shape(payload)
    assert payload["children"]["total_children"] == 0
    assert payload["children"]["time_to_first_delegation_s"] is None
    assert payload["children"]["aggregate_execution_s"] in (None, 0.0)
    assert payload["children"]["effective_parallelism"] is None


def test_parallel_tool_batch_reports_aggregate_and_wall(modules, tmp_path):
    db = build_state_db(
        tmp_path / "state.db",
        sessions=[session_row(SESSION_ID, ended_at=BASE_UTC + 2.0)],
    )
    snap = empty_snapshot()
    snap["turns"] = [make_turn(start=BASE_MONO, end=BASE_MONO + 2.0)]
    snap["tools"] = [
        make_tool(tool_call_id=f"t{i}", name="read_file", start=BASE_MONO, duration=2.0, is_error=(i == 0))
        for i in range(4)
    ]
    payload = collect(
        modules,
        SESSION_ID,
        agent=FakeAgent(snapshot=snap),
        db_path=db,
        now_utc=BASE_UTC + 2.0,
        now_mono=BASE_MONO + 2.0,
    )
    assert_payload_shape(payload)
    tools = payload["tools"]
    assert tools["total_calls"] == 4
    assert tools["measured_calls"] == 4
    assert tools["total_failures"] == 1
    assert tools["aggregate_time_s"] == pytest.approx(8.0)
    assert tools["wall_time_s"] == pytest.approx(2.0)
    assert tools["peak_concurrency"] == 4
    assert tools["concurrency_factor"] == pytest.approx(4.0)
    assert tools["by_tool"][0]["tool_name"] == "read_file"
    assert tools["by_tool"][0]["failure_rate"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Layer B: nested delegation rollup + sibling exclusion
# ---------------------------------------------------------------------------


def _nested_delegation_db(tmp_path):
    sessions = [
        session_row(
            "sess-root",
            ended_at=BASE_UTC + 12.0,
            input_tokens=300,
            output_tokens=150,
            cache_read_tokens=100,
            cache_write_tokens=10,
            reasoning_tokens=20,
            api_call_count=3,
            estimated_cost_usd=0.10,
        ),
        session_row(
            "sess-orch",
            parent="sess-root",
            model_config={"_delegate_from": "sess-root"},
            source="delegate",
            model="gpt-5-mini",
            input_tokens=400,
            output_tokens=200,
            cache_read_tokens=50,
            cache_write_tokens=5,
            api_call_count=4,
            estimated_cost_usd=0.20,
            ended_at=BASE_UTC + 11.0,
        ),
        session_row(
            "sess-leaf1",
            parent="sess-orch",
            model_config={"_delegate_from": "sess-orch"},
            source="delegate",
            model="gpt-5-mini",
            input_tokens=100,
            output_tokens=50,
            cache_read_tokens=20,
            cache_write_tokens=1,
            api_call_count=2,
            estimated_cost_usd=0.05,
            ended_at=BASE_UTC + 10.0,
        ),
        session_row(
            "sess-leaf2",
            parent="sess-orch",
            model_config={"_delegate_from": "sess-orch"},
            source="delegate",
            model="gpt-5-mini",
            input_tokens=120,
            output_tokens=60,
            cache_read_tokens=30,
            cache_write_tokens=2,
            api_call_count=2,
            estimated_cost_usd=0.06,
            ended_at=BASE_UTC + 10.0,
        ),
        # /branch and /reset siblings carry a parent_session_id but must never count as delegation.
        session_row(
            "sess-branch",
            parent="sess-root",
            model_config={"_branched_from": "sess-root"},
            source="cli",
            model="branch-model",
            api_call_count=1,
            estimated_cost_usd=9.99,
        ),
        session_row(
            "sess-reset",
            parent="sess-root",
            model_config={"_reset_from": "sess-root"},
            source="cli",
            model="reset-model",
            api_call_count=1,
            estimated_cost_usd=8.88,
        ),
    ]
    usage = [
        usage_row("sess-root", api=3, inp=300, out=150, cache_read=100, cache_write=10, reasoning=20, estimated=0.10),
        usage_row("sess-orch", model="gpt-5-mini", api=4, inp=400, out=200, cache_read=50, cache_write=5, estimated=0.20),
        usage_row("sess-leaf1", model="gpt-5-mini", api=2, inp=100, out=50, cache_read=20, cache_write=1, estimated=0.05),
        usage_row("sess-leaf2", model="gpt-5-mini", api=2, inp=120, out=60, cache_read=30, cache_write=2, estimated=0.06),
        usage_row("sess-branch", model="branch-model", api=1, inp=999, out=999, estimated=9.99),
        usage_row("sess-reset", model="reset-model", api=1, inp=888, out=888, estimated=8.88),
    ]
    return build_state_db(tmp_path / "state.db", sessions=sessions, model_usage=usage)


def test_nested_delegation_tokens_and_cost_roll_up_exactly_once(modules, tmp_path):
    db = _nested_delegation_db(tmp_path)
    payload = collect(modules, "sess-root", db_path=db)
    assert_payload_shape(payload)

    tokens = payload["tokens"]
    # direct == coordinator's own persisted usage only.
    assert_bucket(
        tokens["direct"],
        uncached=300,
        cache_read=100,
        cache_write=10,
        output=150,
        total=560,
        api_calls=3,
    )
    # delegated == orchestrator + 2 leaves, each counted exactly once (920 uncached total).
    assert_bucket(
        tokens["delegated"],
        uncached=620,
        cache_read=100,
        cache_write=8,
        output=310,
        total=1038,
        api_calls=8,
    )
    # inclusive == direct + auxiliary + delegated; branch/reset siblings (999/888) excluded.
    assert_bucket(
        tokens["inclusive"],
        uncached=920,
        cache_read=200,
        cache_write=18,
        output=460,
        total=1598,
        api_calls=11,
    )
    assert tokens["inclusive"]["total_tokens"] == tokens["direct"]["total_tokens"] + tokens["delegated"]["total_tokens"]
    assert tokens["inclusive"]["total_tokens"] != 1598 + 1038  # never double-count descendants

    cost = tokens["cost"]
    assert cost["delegated"]["estimated_usd"] == pytest.approx(0.31)
    assert cost["inclusive"]["estimated_usd"] == pytest.approx(0.41)
    assert cost["direct"]["estimated_usd"] == pytest.approx(0.10)

    children = payload["children"]
    assert children["total_children"] == 3
    assert children["outcomes"]["completed"] == 3
    cvd = children["coordinator_vs_delegated"]
    assert cvd["coordinator_api_calls"] == 3
    assert cvd["delegated_api_calls"] == 8
    assert cvd["coordinator_tokens"]["total_tokens"] == 560
    assert cvd["delegated_tokens"]["total_tokens"] == 1038
    assert cvd["delegated_token_share"] == pytest.approx(1038 / 1598)
    assert isinstance(cvd["coordinator_cost"], dict)
    assert isinstance(cvd["delegated_cost"], dict)

    model_names = {row["model"] for row in payload["models"]["by_model_role"]}
    assert "gpt-5" in model_names
    assert "gpt-5-mini" in model_names
    assert "branch-model" not in model_names
    assert "reset-model" not in model_names


def test_branch_and_reset_siblings_are_not_delegated(modules, tmp_path):
    sessions = [
        session_row(
            "sess-root",
            ended_at=BASE_UTC + 10.0,
            input_tokens=200,
            output_tokens=100,
            api_call_count=2,
        ),
        session_row(
            "sess-branch",
            parent="sess-root",
            model_config={"_branched_from": "sess-root"},
            source="cli",
            api_call_count=5,
            estimated_cost_usd=1.0,
        ),
        session_row(
            "sess-reset",
            parent="sess-root",
            model_config={"_reset_from": "sess-root"},
            source="cli",
            api_call_count=5,
            estimated_cost_usd=2.0,
        ),
    ]
    usage = [
        usage_row("sess-root", api=2, inp=200, out=100, estimated=0.02),
        usage_row("sess-branch", api=5, inp=5000, out=5000, estimated=1.0),
        usage_row("sess-reset", api=5, inp=4000, out=4000, estimated=2.0),
    ]
    db = build_state_db(tmp_path / "state.db", sessions=sessions, model_usage=usage)
    payload = collect(modules, "sess-root", db_path=db)
    assert_payload_shape(payload)
    assert payload["children"]["total_children"] == 0
    assert payload["tokens"]["delegated"]["total_tokens"] in (None, 0)
    assert payload["tokens"]["inclusive"]["total_tokens"] == 300
    assert payload["tokens"]["inclusive"]["api_calls"] == 2
    assert payload["tools"]["total_calls"] == 0


# ---------------------------------------------------------------------------
# Layer B: model switches, resumption, interrupted streams, retries, partials
# ---------------------------------------------------------------------------


def test_model_switch_and_auxiliary_task_split(modules, tmp_path):
    db = build_state_db(
        tmp_path / "state.db",
        sessions=[
            session_row(
                SESSION_ID,
                ended_at=BASE_UTC + 30.0,
                last_activity_at=BASE_UTC + 30.0,
                input_tokens=700,
                output_tokens=350,
                api_call_count=8,
                estimated_cost_usd=0.08,
            )
        ],
        model_usage=[
            usage_row(SESSION_ID, "gpt-5", provider="openai", api=6, inp=600, out=300, estimated=0.06),
            usage_row(SESSION_ID, "claude-sonnet-4", provider="anthropic", api=2, inp=100, out=50, estimated=0.02),
            usage_row(
                SESSION_ID,
                "gpt-5-mini",
                provider="openai",
                task="summarize-title",
                api=1,
                inp=40,
                out=10,
                estimated=0.001,
            ),
        ],
    )
    payload = collect(modules, SESSION_ID, db_path=db, now_utc=BASE_UTC + 30.0, now_mono=BASE_MONO + 30.0)
    assert_payload_shape(payload)
    assert payload["tokens"]["direct"]["api_calls"] == 8
    assert payload["tokens"]["direct"]["total_tokens"] == 1050
    assert payload["tokens"]["auxiliary"]["total_tokens"] == 50
    assert payload["tokens"]["by_aux_task"]["summarize-title"]["total_tokens"] == 50
    assert payload["tokens"]["inclusive"]["total_tokens"] == 1100
    models = payload["models"]["by_model_role"]
    direct_models = {row["model"] for row in models if row["role"] == "direct"}
    assert {"gpt-5", "claude-sonnet-4"} <= direct_models
    assert any(row["role"] == "auxiliary" and row["task"] == "summarize-title" for row in models)
    assert isinstance(payload["session"]["resumed"], bool)
    assert payload["session"]["session_age_s"] == pytest.approx(30.0)


def test_session_resumption_keeps_history_age_but_current_turn_timing(modules, tmp_path):
    # Session started long ago (resumed); the live telemetry only knows the current turn.
    db = build_state_db(
        tmp_path / "state.db",
        sessions=[
            session_row(
                SESSION_ID,
                started_at=BASE_UTC - 3600.0,
                ended_at=None,
                end_reason=None,
                last_activity_at=BASE_UTC + 10.0,
            )
        ],
    )
    snap = empty_snapshot()
    snap["turns"] = [make_turn(start=BASE_MONO, end=BASE_MONO + 10.0)]
    payload = collect(
        modules,
        SESSION_ID,
        agent=FakeAgent(snapshot=snap),
        db_path=db,
        now_utc=BASE_UTC + 10.0,
        now_mono=BASE_MONO + 10.0,
    )
    assert_payload_shape(payload)
    assert payload["session"]["resumed"] is True
    assert payload["session"]["session_age_s"] == pytest.approx(3610.0)
    assert payload["session"]["active_wall_s"] == pytest.approx(10.0)
    assert payload["last_turn"]["duration_s"] == pytest.approx(10.0)


def test_interrupted_retry_partial_stream_debug_summary(modules, tmp_path):
    db = build_state_db(tmp_path / "state.db", sessions=[session_row(SESSION_ID, ended_at=BASE_UTC + 4.0)])
    snap = empty_snapshot()
    snap["turns"] = [make_turn(start=BASE_MONO, end=BASE_MONO + 4.0, api_calls=4, retries=1)]
    snap["requests"] = [
        make_request(request_id="r1", start=BASE_MONO, latency=1.5, output=100),
        make_request(
            request_id="r2",
            start=BASE_MONO + 1.0,
            latency=0.5,
            status="retried",
            attempt=2,
            usage_available=False,
            ttfc=None,
            ttft=None,
            generation=None,
            error="stream reset by peer",
        ),
        make_request(
            request_id="r3",
            start=BASE_MONO + 2.0,
            latency=1.0,
            status="partial_stream",
            ttfc=0.3,
            ttft=None,
            generation=None,
            output=20,
            finish_reason="length",
        ),
        make_request(
            request_id="r4",
            start=BASE_MONO + 3.0,
            latency=1.0,
            status="interrupted",
            usage_available=False,
            ttfc=None,
            ttft=None,
            generation=None,
            error="cancelled by user",
        ),
    ]
    snap["debug_events"] = [
        {
            "timestamp_utc": BASE_UTC + 1.0,
            "kind": "retry",
            "turn_id": "turn-1",
            "request_id": "r2",
            "model": "gpt-5",
            "provider": "openai",
            "attempt": 2,
            "http_status": 502,
            "duration_s": 0.5,
            "reason": "http_502",
            "message": "retrying after 502",
        },
        {
            "timestamp_utc": BASE_UTC + 2.0,
            "kind": "partial_stream",
            "turn_id": "turn-1",
            "request_id": "r3",
            "model": "gpt-5",
            "provider": "openai",
            "attempt": 1,
            "http_status": 200,
            "duration_s": 1.0,
            "reason": "finish_reason_length",
            "message": "stream ended early",
        },
        {
            "timestamp_utc": BASE_UTC + 3.0,
            "kind": "cancellation",
            "turn_id": "turn-1",
            "request_id": "r4",
            "model": "gpt-5",
            "provider": "openai",
            "attempt": 1,
            "http_status": None,
            "duration_s": 1.0,
            "reason": "user_cancel",
            "message": "cancelled by user",
        },
        {
            "timestamp_utc": BASE_UTC + 3.5,
            "kind": "error",
            "turn_id": "turn-1",
            "request_id": "r4",
            "model": "gpt-5",
            "provider": "openai",
            "attempt": 1,
            "http_status": 500,
            "duration_s": 1.0,
            "reason": "provider_error",
            "message": "provider returned 500",
        },
    ]
    payload = collect(
        modules,
        SESSION_ID,
        agent=FakeAgent(snapshot=snap),
        db_path=db,
        now_utc=BASE_UTC + 4.0,
        now_mono=BASE_MONO + 4.0,
    )
    assert_payload_shape(payload)
    summary = payload["debug"]["summary"]
    assert summary["requests"] == 4
    assert summary["retries"] == 1
    assert summary["partial_streams"] == 1
    assert summary["cancellations"] == 1
    assert summary["errors"] == 1

    timings = payload["timings"]
    assert timings["ttfc"]["count"] == 2  # r1 + r3 only
    assert timings["ttft"]["count"] == 1  # r1 only
    assert timings["generation_duration"]["count"] == 1
    assert payload["tokens"]["direct"]["api_calls"] == 4
    assert payload["tokens"]["direct"]["output_tokens"] == 120  # 100 + 20, unavailable requests contribute no tokens


# ---------------------------------------------------------------------------
# Layer B: legacy schemas / missing usage
# ---------------------------------------------------------------------------


def test_legacy_schema_without_session_model_usage(modules, tmp_path):
    db = build_state_db(
        tmp_path / "legacy.db",
        sessions=[
            {
                "id": SESSION_ID,
                "source": "cli",
                "model": "legacy-model",
                "started_at": BASE_UTC - 600.0,
                "ended_at": BASE_UTC - 300.0,
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_read_tokens": 200,
                "cache_write_tokens": 0,
                "message_count": 4,
                "tool_call_count": 2,
                "title": "legacy",
                "billing_provider": "openai",
                "billing_mode": "api",
                "estimated_cost_usd": 0.05,
                "cost_status": "estimated",
            }
        ],
        messages=[
            message_row(SESSION_ID, "user", "hello", ts=BASE_UTC - 590.0),
            message_row(SESSION_ID, "assistant", "hi", ts=BASE_UTC - 580.0),
            message_row(SESSION_ID, "user", "again", ts=BASE_UTC - 500.0),
            message_row(SESSION_ID, "assistant", "done", ts=BASE_UTC - 490.0),
        ],
        legacy=True,
    )
    payload = collect(modules, SESSION_ID, db_path=db, now_utc=BASE_UTC, now_mono=BASE_MONO)
    assert_payload_shape(payload)
    assert payload["session"]["legacy_historical"] is True
    assert payload["session"]["turn_count"] >= 1
    assert_bucket(
        payload["tokens"]["direct"],
        uncached=1000,
        cache_read=200,
        cache_write=0,
        output=500,
        total=1700,
    )
    assert payload["timings"]["ttfc"] is None
    assert payload["timings"]["ttft"] is None
    assert payload["timings"]["stall_count"] is None
    assert payload["last_turn"] is not None
    assert payload["last_turn"]["duration_s"] is None
    assert payload["last_turn"]["ttfc_s"] is None
    assert payload["last_turn"]["ttft_s"] is None


def test_legacy_schema_without_reasoning_tokens_column(modules, tmp_path):
    """A pre-reasoning schema (no ``reasoning_tokens`` column anywhere) still preserves totals."""
    db = build_state_db(
        tmp_path / "legacy2.db",
        sessions=[
            session_row(
                SESSION_ID,
                started_at=BASE_UTC,
                ended_at=BASE_UTC + 5.0,
                input_tokens=750,
                output_tokens=250,
                cache_read_tokens=0,
                cache_write_tokens=0,
                api_call_count=2,
                message_count=2,
                tool_call_count=1,
                estimated_cost_usd=0.01,
            )
        ],
        model_usage=[usage_row(SESSION_ID, api=2, inp=750, out=250, estimated=0.01)],
        no_reasoning=True,
    )
    payload = collect(modules, SESSION_ID, db_path=db)
    assert_payload_shape(payload)
    assert payload["tokens"]["direct"]["available"] is True
    assert payload["tokens"]["direct"]["total_tokens"] == 1000
    assert payload["tokens"]["direct"]["output_tokens"] == 250
    assert payload["tokens"]["direct"]["api_calls"] == 2


def test_missing_provider_usage_is_unavailable_not_zero(modules, tmp_path):
    db = build_state_db(
        tmp_path / "state.db",
        sessions=[
            session_row(
                SESSION_ID,
                input_tokens=None,
                output_tokens=None,
                cache_read_tokens=None,
                cache_write_tokens=None,
                reasoning_tokens=None,
                api_call_count=None,
            )
        ],
    )
    snap = empty_snapshot()
    snap["turns"] = [make_turn(start=BASE_MONO, end=BASE_MONO + 1.0)]
    snap["requests"] = [
        make_request(
            request_id="r-missing",
            start=BASE_MONO,
            latency=1.0,
            usage_available=False,
            ttfc=None,
            ttft=None,
            generation=None,
        )
    ]
    payload = collect(
        modules,
        SESSION_ID,
        agent=FakeAgent(snapshot=snap),
        db_path=db,
        now_utc=BASE_UTC + 1.0,
        now_mono=BASE_MONO + 1.0,
    )
    assert_payload_shape(payload)
    direct = payload["tokens"]["direct"]
    assert direct["available"] is False
    for key in ("input_tokens", "output_tokens", "total_tokens", "uncached_input_tokens"):
        assert direct[key] is None, key
    assert payload["tokens"]["inclusive"]["available"] is False
    assert payload["tokens"]["inclusive"]["total_tokens"] is None


# ---------------------------------------------------------------------------
# Layer B: adversarial redaction
# ---------------------------------------------------------------------------


def _secret_laden_fixture(tmp_path):
    secret_text = (
        "key=" + SK_KEY + "; Authorization: Bearer " + JWT + "; " + BASIC_HEADER + "; " + URL_WITH_CREDS
    )
    db = build_state_db(
        tmp_path / "state.db",
        sessions=[session_row(SESSION_ID, ended_at=BASE_UTC + 5.0)],
        messages=[
            message_row(SESSION_ID, "user", RAW_PROMPT_SENTINEL),
            message_row(SESSION_ID, "tool", TOOL_PAYLOAD_SENTINEL, tool_name="terminal"),
        ],
    )
    snap = empty_snapshot()
    snap["turns"] = [
        make_turn(
            start=BASE_MONO,
            end=BASE_MONO + 5.0,
            error=secret_text,
            tokens=build_token_bucket(uncached_input_tokens=100, output_tokens=50),
        )
    ]
    snap["requests"] = [
        make_request(
            request_id="r-secret",
            start=BASE_MONO,
            latency=1.0,
            status="error",
            error=secret_text,
            error_type="provider_error",
        )
    ]
    snap["children"] = [
        make_child(
            subagent_id="c-secret",
            start=BASE_MONO,
            end=BASE_MONO + 5.0,
            status="failed",
            error=secret_text,
        )
    ]
    snap["debug_events"] = [
        {
            "timestamp_utc": BASE_UTC + 1.0,
            "kind": "error",
            "turn_id": "turn-1",
            "request_id": "r-secret",
            "model": "gpt-5",
            "provider": "openai",
            "attempt": 1,
            "http_status": 401,
            "duration_s": 1.0,
            "reason": "invalid_api_key",
            "message": secret_text,
        }
    ]
    return db, FakeAgent(snapshot=snap)


def test_debug_and_json_redact_secrets_with_redaction_preference_disabled(modules, tmp_path, monkeypatch):
    import hermes_constants

    monkeypatch.setenv("HERMES_REDACT_SECRETS", "false")
    monkeypatch.setattr(redact_mod, "_REDACT_ENABLED", False, raising=False)
    monkeypatch.setattr(hermes_constants, "get_hermes_home_override", lambda: None, raising=False)
    assert redact_mod._redact_enabled() is False

    db, agent = _secret_laden_fixture(tmp_path)
    payload = collect(
        modules,
        SESSION_ID,
        agent=agent,
        db_path=db,
        now_utc=BASE_UTC + 5.0,
        now_mono=BASE_MONO + 5.0,
    )
    assert_payload_shape(payload)

    # The payload itself (what /stats json serializes) must already be sanitized.
    payload_text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    assert_no_secret_or_sentinel(payload_text, where="collected payload")

    debug_text = render(modules, payload, "debug")
    assert_no_secret_or_sentinel(debug_text, where="/stats debug")
    json_text = render(modules, payload, "json")
    assert_no_secret_or_sentinel(json_text, where="/stats json")
    json.loads(json_text)  # still valid machine-readable JSON


def test_every_rendered_subcommand_redacts_secrets_and_raw_sentinels(modules, tmp_path):
    db, agent = _secret_laden_fixture(tmp_path)
    payload = collect(
        modules,
        SESSION_ID,
        agent=agent,
        db_path=db,
        now_utc=BASE_UTC + 5.0,
        now_mono=BASE_MONO + 5.0,
    )
    for subcommand in ("", *STATS_SUBCOMMANDS):
        text = render(modules, payload, subcommand)
        assert isinstance(text, str)
        assert_no_secret_or_sentinel(text, where=f"/stats {subcommand or '(summary)'}")


# ---------------------------------------------------------------------------
# Layer B: zero LLM / zero network / zero context mutation
# ---------------------------------------------------------------------------


_ZERO_NETWORK_COMMANDS = [
    ("stats", ""),
    ("stats", "last"),
    ("stats", "tokens"),
    ("stats", "tools"),
    ("stats", "models"),
    ("stats", "children"),
    ("stats", "debug"),
    ("stats", "json"),
    ("tokens", "tokens"),
]


def _install_network_guards(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("/stats attempted network or LLM I/O")

    monkeypatch.setattr(socket.socket, "connect", boom, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", boom, raising=True)
    monkeypatch.setattr(socket, "create_connection", boom, raising=True)

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", boom, raising=True)

    try:
        import openai
    except Exception:  # pragma: no cover - openai is a hard dep in practice
        openai = None
    if openai is not None:
        for attr in ("OpenAI", "AsyncOpenAI", "AzureOpenAI", "AsyncAzureOpenAI"):
            if hasattr(openai, attr):
                monkeypatch.setattr(openai, attr, boom, raising=True)


@pytest.mark.parametrize(
    ("command", "subcommand"),
    _ZERO_NETWORK_COMMANDS,
    ids=[f"{cmd}{'-' + sub if sub else ''}" for cmd, sub in _ZERO_NETWORK_COMMANDS],
)
def test_stats_commands_do_zero_network_and_leave_history_unchanged(
    modules, tmp_path, monkeypatch, command, subcommand
):
    db, agent = _secret_laden_fixture(tmp_path)
    # Give the collector a realistic conversation it must never mutate.
    agent.conversation_history.append({"role": "user", "content": "second prompt"})
    before_history = json.dumps(agent.conversation_history, sort_keys=True, ensure_ascii=False).encode()
    before_snapshot = copy.deepcopy(agent._session_telemetry._snapshot)

    _install_network_guards(monkeypatch)
    payload = collect(
        modules,
        SESSION_ID,
        agent=agent,
        db_path=db,
        now_utc=BASE_UTC + 5.0,
        now_mono=BASE_MONO + 5.0,
    )
    text = render(modules, payload, subcommand)
    assert isinstance(text, str) and text

    after_history = json.dumps(agent.conversation_history, sort_keys=True, ensure_ascii=False).encode()
    assert hashlib.sha256(after_history).hexdigest() == hashlib.sha256(before_history).hexdigest()
    assert agent._session_telemetry._snapshot == before_snapshot


# ---------------------------------------------------------------------------
# Layer B: payload/render contract details
# ---------------------------------------------------------------------------


def test_collector_is_read_only_on_sqlite(modules, tmp_path):
    db = _nested_delegation_db(tmp_path)
    before_bytes = db.read_bytes()
    before_hash = hashlib.sha256(before_bytes).hexdigest()
    before_stat = db.stat()

    payload = collect(modules, "sess-root", db_path=db)
    assert_payload_shape(payload)

    after_bytes = db.read_bytes()
    assert hashlib.sha256(after_bytes).hexdigest() == before_hash
    assert len(after_bytes) == len(before_bytes)
    assert db.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert not (tmp_path / "state.db-wal").exists()
    assert not (tmp_path / "state.db-shm").exists()

    con = sqlite3.connect(str(db))
    try:
        counts = {
            table: con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("sessions", "session_model_usage", "messages")
        }
    finally:
        con.close()
    assert counts["sessions"] == 6
    assert counts["session_model_usage"] == 6


def test_render_json_is_pure_machine_readable_json(modules, tmp_path):
    db, agent = _secret_laden_fixture(tmp_path)
    payload = collect(
        modules,
        SESSION_ID,
        agent=agent,
        db_path=db,
        now_utc=BASE_UTC + 5.0,
        now_mono=BASE_MONO + 5.0,
    )
    text = render(modules, payload, "json")
    assert text.startswith("{")
    assert not text.startswith(" ")
    assert json.loads(text) == payload


def test_unknown_stats_subcommand_lists_valid_subcommands(modules, tmp_path):
    db = build_state_db(tmp_path / "state.db", sessions=[session_row(SESSION_ID)])
    payload = collect(modules, SESSION_ID, db_path=db)
    text = render(modules, payload, "bogus")
    lowered = text.lower()
    for subcommand in STATS_SUBCOMMANDS:
        assert subcommand in lowered


def test_stats_and_tokens_commands_are_registered(modules):
    commands = pytest.importorskip("hermes_cli.commands")
    registry = {cmd.name: cmd for cmd in commands.COMMAND_REGISTRY}
    assert "stats" in registry
    assert "tokens" in registry
    stats = registry["stats"]
    tokens = registry["tokens"]
    assert stats.subcommands == STATS_SUBCOMMANDS
    assert stats.busy_policy == "dispatch"
    assert tokens.busy_policy == "dispatch"
    assert "tokens" in tokens.description.lower() or "token" in tokens.description.lower()
