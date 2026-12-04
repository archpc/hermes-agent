"""Deterministic, offline tests for the read-only session stats collector."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from hermes_cli.stats_collector import _resolve_db_path, collect_session_stats

NOW = 1_700_000_000.0


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------

_SESSIONS_DDL = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    source TEXT,
    model TEXT,
    model_config TEXT,
    parent_session_id TEXT,
    started_at REAL,
    ended_at REAL,
    end_reason TEXT,
    message_count INTEGER DEFAULT 0,
    tool_call_count INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cache_read_tokens INTEGER DEFAULT 0,
    cache_write_tokens INTEGER DEFAULT 0,
    reasoning_tokens INTEGER DEFAULT 0,
    billing_provider TEXT,
    billing_base_url TEXT,
    billing_mode TEXT,
    estimated_cost_usd REAL,
    actual_cost_usd REAL,
    cost_status TEXT,
    cost_source TEXT,
    pricing_version TEXT,
    title TEXT,
    display_name TEXT,
    api_call_count INTEGER DEFAULT 0,
    session_key TEXT,
    profile_name TEXT,
    last_activity_at REAL,
    compression_fallback_streak INTEGER DEFAULT 0,
    compression_ineffective_count INTEGER DEFAULT 0,
    compression_overload_streak INTEGER DEFAULT 0
);
"""

_USAGE_DDL = """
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
    cost_source TEXT
);
"""

_MESSAGES_DDL = """
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT,
    timestamp REAL NOT NULL
);
"""

_DELEGATIONS_DDL = """
CREATE TABLE async_delegations (
    delegation_id TEXT PRIMARY KEY,
    origin_session TEXT NOT NULL,
    parent_session_id TEXT,
    state TEXT NOT NULL,
    dispatched_at REAL NOT NULL,
    completed_at REAL
);
"""


def make_db(tmp_path: Path, *, full: bool = True, tables: tuple[str, ...] | None = None) -> Path:
    path = tmp_path / "state.db"
    conn = sqlite3.connect(path)
    wanted = tables or (("sessions", "session_model_usage", "messages", "async_delegations") if full else ("sessions",))
    if "sessions" in wanted:
        conn.executescript(_SESSIONS_DDL)
    if "session_model_usage" in wanted:
        conn.executescript(_USAGE_DDL)
    if "messages" in wanted:
        conn.executescript(_MESSAGES_DDL)
    if "async_delegations" in wanted:
        conn.executescript(_DELEGATIONS_DDL)
    conn.commit()
    conn.close()
    return path


def add_session(conn: sqlite3.Connection, **values) -> None:
    values.setdefault("source", "local")
    values.setdefault("started_at", NOW - 100)
    keys = ", ".join(values)
    placeholders = ", ".join("?" * len(values))
    conn.execute(f"INSERT INTO sessions ({keys}) VALUES ({placeholders})", tuple(values.values()))


def add_usage(conn: sqlite3.Connection, **values) -> None:
    values.setdefault("model", "gpt-5")
    values.setdefault("billing_provider", "openai")
    values.setdefault("task", "")
    values.setdefault("api_call_count", 1)
    keys = ", ".join(values)
    placeholders = ", ".join("?" * len(values))
    conn.execute(f"INSERT INTO session_model_usage ({keys}) VALUES ({placeholders})", tuple(values.values()))


class FakeTelemetry:
    def __init__(self, snapshot: dict):
        self._snapshot = snapshot
        self.calls: list[dict] = []

    def snapshot(self, **kwargs):
        self.calls.append(dict(kwargs))
        return json.loads(json.dumps(self._snapshot))


class FakeAgent:
    def __init__(self, snapshot: dict | None = None, **attrs):
        self.session_id = attrs.pop("session_id", "s1")
        self.model = attrs.pop("model", "gpt-5")
        self.provider = attrs.pop("provider", "openai")
        for key, value in attrs.items():
            setattr(self, key, value)
        self._session_telemetry = FakeTelemetry(snapshot or {})


class FakeStore:
    def __init__(self, db_path: Path, queue: list | None = None):
        self.db_path = db_path
        self._token_queue = list(queue or [])


def turn(turn_id: str = "t1", *, start: float = NOW - 90, end: float | None = NOW - 30, **extra):
    data = {
        "turn_id": turn_id,
        "task_id": "task",
        "session_id": "s1",
        "status": "completed",
        "exit_reason": None,
        "started_at_utc": start,
        "ended_at_utc": end,
        "start_mono": 1.0,
        "end_mono": 2.0,
        "duration_s": (end - start) if end is not None else None,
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
        "api_calls": 1,
        "retries": 0,
        "reconnects": 0,
        "stalls": 0,
        "tool_calls": 0,
        "tool_failures": 0,
        "ttfc_s": None,
        "ttft_s": None,
        "generation_s": None,
        "output_tok_per_s": None,
        "tokens": {},
        "error": None,
    }
    data.update(extra)
    return data


def request(request_id: str = "r1", **extra):
    data = {
        "request_id": request_id,
        "turn_id": "t1",
        "session_id": "s1",
        "role": "direct",
        "task": "",
        "model": "gpt-5",
        "provider": "openai",
        "api_mode": "responses",
        "streaming": True,
        "attempt": 1,
        "started_at_utc": NOW - 90,
        "ended_at_utc": NOW - 80,
        "start_mono": 1.0,
        "first_chunk_mono": 1.5,
        "first_content_mono": 1.6,
        "end_mono": 10.0,
        "latency_s": 10.0,
        "ttfc_s": 0.5,
        "ttft_s": 0.6,
        "generation_s": 8.5,
        "chunk_count": 10,
        "stall_count": 0,
        "max_inter_chunk_gap_s": None,
        "inter_chunk_gaps_s": [],
        "status": "ok",
        "http_status": 200,
        "finish_reason": "stop",
        "usage_available": True,
        "uncached_input_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": None,
        "error_type": None,
        "error": None,
    }
    data.update(extra)
    return data


def child(index: int, *, start: float, end: float, **extra):
    data = {
        "subagent_id": f"sa-{index}",
        "child_session_id": f"child-{index}",
        "parent_session_id": "s1",
        "batch_id": None,
        "task_index": index,
        "role": "researcher",
        "depth": 1,
        "model": "gpt-5",
        "provider": "openai",
        "status": "completed",
        "dispatched_at_utc": start,
        "started_at_utc": start,
        "ended_at_utc": end,
        "dispatch_mono": 1.0,
        "start_mono": start,
        "first_llm_mono": start + 0.5,
        "end_mono": end,
        "queue_wait_s": 0.0,
        "startup_overhead_s": 0.5,
        "duration_s": end - start,
        "api_calls": 1,
        "tool_calls": 0,
        "tokens": {},
        "estimated_cost_usd": None,
        "actual_cost_usd": None,
        "cost_status": None,
        "error": None,
    }
    data.update(extra)
    return data


def snapshot(**extra):
    data = {
        "session_started_mono": 0.0,
        "session_started_utc": NOW - 90,
        "stall_threshold_s": 2.0,
        "active_turn": None,
        "turns": [],
        "requests": [],
        "tools": [],
        "compressions": [],
        "children": [],
        "debug_events": [],
    }
    data.update(extra)
    return data


# ---------------------------------------------------------------------------
# 1. concurrent children: 3 x 10s overlapping
# ---------------------------------------------------------------------------


def test_three_concurrent_children_aggregate_vs_wall(tmp_path):
    db = make_db(tmp_path)
    children = [
        child(0, start=NOW - 60, end=NOW - 50),
        child(1, start=NOW - 60, end=NOW - 50),
        child(2, start=NOW - 60, end=NOW - 50),
    ]
    agent = FakeAgent(snapshot(children=children))
    stats = collect_session_stats("s1", agent=agent, db_path=db, now_utc=NOW)

    kids = stats["children"]
    assert kids["aggregate_execution_s"] == pytest.approx(30.0)
    assert kids["wall_time_s"] == pytest.approx(10.0)
    assert kids["peak_concurrency"] == 3
    assert kids["effective_parallelism"] == pytest.approx(3.0)
    assert kids["total_children"] == 3
    assert kids["outcomes"]["completed"] == 3
    assert kids["task_duration"]["count"] == 3
    # 3 concurrent children are not a serial bottleneck.
    assert not any("serial" in warning for warning in kids["orchestration_warnings"])


def test_serial_children_emit_bottleneck_warning(tmp_path):
    db = make_db(tmp_path)
    children = [
        child(0, start=NOW - 90, end=NOW - 80),
        child(1, start=NOW - 80, end=NOW - 70),
        child(2, start=NOW - 70, end=NOW - 60),
    ]
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(children=children)), db_path=db, now_utc=NOW
    )
    kids = stats["children"]
    assert kids["aggregate_execution_s"] == pytest.approx(30.0)
    assert kids["wall_time_s"] == pytest.approx(30.0)
    assert kids["peak_concurrency"] == 1
    assert any("serial multi-child bottleneck" in warning for warning in kids["orchestration_warnings"])


def test_child_overhead_warning(tmp_path):
    db = make_db(tmp_path)
    children = [
        child(0, start=NOW - 60, end=NOW - 40, queue_wait_s=5.0, startup_overhead_s=5.0),
        child(1, start=NOW - 40, end=NOW - 20, queue_wait_s=5.0, startup_overhead_s=5.0),
    ]
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(children=children)), db_path=db, now_utc=NOW
    )
    assert any(
        "startup+queue overhead" in warning
        for warning in stats["children"]["orchestration_warnings"]
    )


# ---------------------------------------------------------------------------
# 2. token arithmetic and provider normalization
# ---------------------------------------------------------------------------


def test_token_arithmetic_and_provider_normalization(tmp_path):
    db = make_db(tmp_path)
    requests = [
        request(
            "r-openai",
            model="gpt-5",
            provider="openai-codex",
            streaming=True,
            uncached_input_tokens=1000,
            cache_read_tokens=400,
            cache_write_tokens=100,
            output_tokens=200,
            reasoning_tokens=80,
            generation_s=10.0,
            latency_s=12.0,
        ),
        request(
            "r-anthropic",
            role="auxiliary",
            task="vision",
            model="claude-sonnet-4-6",
            provider="anthropic-oauth",
            streaming=True,
            uncached_input_tokens=500,
            cache_read_tokens=200,
            cache_write_tokens=50,
            output_tokens=100,
            reasoning_tokens=None,
            generation_s=5.0,
            latency_s=7.0,
        ),
    ]
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(requests=requests)), db_path=db, now_utc=NOW
    )
    direct = stats["tokens"]["direct"]
    assert direct["uncached_input_tokens"] == 1000
    assert direct["cache_read_tokens"] == 400
    assert direct["cache_write_tokens"] == 100
    assert direct["input_tokens"] == 1500  # 1000 + 400 + 100, never double counting cache
    assert direct["output_tokens"] == 200
    assert direct["reasoning_tokens"] == 80  # detail only
    assert direct["total_tokens"] == 1700  # 1500 + 200, reasoning NOT added again
    assert direct["cache_hit_rate"] == pytest.approx(400 / 1500)

    aux = stats["tokens"]["auxiliary"]
    assert aux["input_tokens"] == 750
    assert aux["total_tokens"] == 850
    assert aux["reasoning_tokens"] is None
    assert stats["tokens"]["by_aux_task"]["vision"]["total_tokens"] == 850

    inclusive = stats["tokens"]["inclusive"]
    assert inclusive["total_tokens"] == direct["total_tokens"] + aux["total_tokens"]
    assert inclusive["reasoning_tokens"] == 80
    assert inclusive["api_calls"] == 2

    roles = {(m["model"], m["provider"], m["role"]) for m in stats["models"]["by_model_role"]}
    assert ("gpt-5", "openai", "direct") in roles
    assert ("claude-sonnet-4-6", "anthropic", "auxiliary") in roles


def test_deepseek_cache_hits_and_reasoning_not_double_counted(tmp_path):
    db = make_db(tmp_path)
    req = request(
        provider="deepseek",
        model="deepseek-v4-flash",
        uncached_input_tokens=300,
        cache_read_tokens=700,
        cache_write_tokens=0,
        output_tokens=50,
        reasoning_tokens=30,
    )
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(requests=[req])), db_path=db, now_utc=NOW
    )
    bucket = stats["tokens"]["direct"]
    assert bucket["input_tokens"] == 1000
    assert bucket["cache_hit_rate"] == pytest.approx(0.7)
    assert bucket["total_tokens"] == 1050


# ---------------------------------------------------------------------------
# 3. lineage partitioning: direct + auxiliary + delegated, no double counting
# ---------------------------------------------------------------------------


def _lineage_db(tmp_path: Path) -> Path:
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 500, end_reason="compression")
    add_session(conn, id="c1", parent_session_id="s1", started_at=NOW - 400)
    add_session(conn, id="d1", parent_session_id="s1", started_at=NOW - 300,
                model_config=json.dumps({"_delegate_from": "s1"}))
    add_session(conn, id="d2", parent_session_id="d1", started_at=NOW - 250,
                model_config=json.dumps({"_delegate_from": "d1"}))
    add_session(conn, id="branch1", parent_session_id="s1", started_at=NOW - 200,
                model_config=json.dumps({"_branched_from": "s1"}))
    add_session(conn, id="reset1", parent_session_id="s1", started_at=NOW - 150,
                model_config=json.dumps({"_reset_from": "s1"}))

    add_usage(conn, session_id="s1", model="gpt-5", billing_provider="openai",
              input_tokens=100, output_tokens=10, cache_read_tokens=20, reasoning_tokens=5,
              actual_cost_usd=0.10, estimated_cost_usd=0.10, cost_status="actual")
    add_usage(conn, session_id="c1", model="gpt-5", billing_provider="openai",
              input_tokens=50, output_tokens=5, actual_cost_usd=0.05, estimated_cost_usd=0.05,
              cost_status="actual")
    add_usage(conn, session_id="s1", task="vision", model="gemini-3.5-flash",
              billing_provider="google", input_tokens=20, output_tokens=2,
              estimated_cost_usd=0.02, cost_status="estimated")
    add_usage(conn, session_id="d1", model="claude-sonnet-4-6", billing_provider="anthropic",
              input_tokens=70, output_tokens=7, actual_cost_usd=0.07, estimated_cost_usd=0.07,
              cost_status="actual")
    add_usage(conn, session_id="d2", model="claude-sonnet-4-6", billing_provider="anthropic",
              input_tokens=30, output_tokens=3, actual_cost_usd=0.03, estimated_cost_usd=0.03,
              cost_status="actual")
    add_usage(conn, session_id="branch1", model="gpt-5", billing_provider="openai",
              input_tokens=999, output_tokens=999, actual_cost_usd=9.99, cost_status="actual")
    add_usage(conn, session_id="reset1", model="gpt-5", billing_provider="openai",
              input_tokens=888, output_tokens=888, actual_cost_usd=8.88, cost_status="actual")
    conn.commit()
    conn.close()
    return db


def test_lineage_partitions_without_double_counting(tmp_path):
    db = _lineage_db(tmp_path)
    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)

    direct = stats["tokens"]["direct"]
    auxiliary = stats["tokens"]["auxiliary"]
    delegated = stats["tokens"]["delegated"]
    inclusive = stats["tokens"]["inclusive"]

    # s1 + its compression continuation c1 are the own lineage; branch/reset children are not.
    assert direct["uncached_input_tokens"] == 150
    assert direct["output_tokens"] == 15
    assert direct["cache_read_tokens"] == 20
    assert direct["api_calls"] == 2
    assert auxiliary["uncached_input_tokens"] == 20
    assert delegated["uncached_input_tokens"] == 100  # d1 + d2, nested delegation included
    assert delegated["output_tokens"] == 10
    assert delegated["api_calls"] == 2

    assert inclusive["uncached_input_tokens"] == 270
    assert inclusive["output_tokens"] == 27
    assert inclusive["total_tokens"] == sum(
        bucket["total_tokens"] for bucket in (direct, auxiliary, delegated)
    )
    assert stats["tokens"]["by_aux_task"]["vision"]["total_tokens"] == 22

    assert stats["tokens"]["cost"]["direct"]["status"] == "actual"
    assert stats["tokens"]["cost"]["direct"]["actual_usd"] == pytest.approx(0.15)
    assert stats["tokens"]["cost"]["inclusive"]["display_usd"] == pytest.approx(0.10 + 0.05 + 0.02 + 0.07 + 0.03)
    assert stats["tokens"]["cost"]["delegated"]["actual_usd"] == pytest.approx(0.10)

    workers = {w["child_session_id"] for w in stats["children"]["workers"]}
    assert {"d1", "d2"}.issubset(workers)
    assert "branch1" not in workers and "reset1" not in workers and "c1" not in workers

    # No double counting: inclusive must not absorb branch/reset spend.
    assert inclusive["uncached_input_tokens"] < 999


def test_branch_session_does_not_absorb_source_usage(tmp_path):
    db = _lineage_db(tmp_path)
    # Asking for the branch session must start a fresh usage boundary.
    stats = collect_session_stats("branch1", db_path=db, now_utc=NOW)
    assert stats["tokens"]["direct"]["uncached_input_tokens"] == 999
    assert stats["tokens"]["delegated"]["api_calls"] == 0
    assert stats["tokens"]["inclusive"]["uncached_input_tokens"] == 999


def test_legacy_reset_child_starts_new_usage_boundary(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="p1", started_at=NOW - 400, ended_at=NOW - 300,
                end_reason="session_reset", session_key="wall:abc")
    add_session(conn, id="r1", parent_session_id="p1", started_at=NOW - 300,
                session_key="wall:abc")
    add_usage(conn, session_id="p1", input_tokens=1000, output_tokens=100)
    add_usage(conn, session_id="r1", input_tokens=7, output_tokens=1)
    conn.commit()
    conn.close()
    stats = collect_session_stats("r1", db_path=db, now_utc=NOW)
    assert stats["tokens"]["direct"]["uncached_input_tokens"] == 7
    assert stats["tokens"]["inclusive"]["uncached_input_tokens"] == 7


# ---------------------------------------------------------------------------
# 4. mid-session model and provider switches
# ---------------------------------------------------------------------------


def test_mid_session_model_and_provider_switch_attribution(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", model="gpt-5", billing_provider="openai", api_call_count=2)
    add_usage(conn, session_id="s1", model="gpt-5", billing_provider="openai-codex",
              billing_mode="subscription_included", input_tokens=1000, output_tokens=100,
              estimated_cost_usd=0.0, cost_status="included")
    add_usage(conn, session_id="s1", model="claude-sonnet-4-6", billing_provider="anthropic",
              billing_mode="", input_tokens=2000, output_tokens=200,
              estimated_cost_usd=0.03, cost_status="estimated")
    conn.commit()
    conn.close()

    requests = [
        request("r1", model="gpt-5", provider="openai-codex", uncached_input_tokens=1000,
                output_tokens=100, generation_s=5.0, latency_s=6.0),
        request("r2", model="claude-sonnet-4-6", provider="anthropic", uncached_input_tokens=2000,
                output_tokens=200, generation_s=8.0, latency_s=9.0),
    ]
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(requests=requests)), db_path=db, now_utc=NOW,
        session_db=FakeStore(db, queue=[]),
    )
    # The DB is authoritative for token accounting; live requests only add timings.
    groups = {
        (m["model"], m["provider"], m["billing_mode"]): m for m in stats["models"]["by_model_role"]
    }
    assert ("gpt-5", "openai", "subscription") in groups
    assert ("claude-sonnet-4-6", "anthropic", "unknown") in groups
    assert groups[("gpt-5", "openai", "subscription")]["api_calls"] == 1
    assert groups[("claude-sonnet-4-6", "anthropic", "unknown")]["api_calls"] == 1
    assert stats["tokens"]["direct"]["uncached_input_tokens"] == 3000
    assert stats["tokens"]["cost"]["direct"]["status"] == "mixed"


def test_mid_session_switch_live_only_groups_both_models(tmp_path):
    db = make_db(tmp_path, full=False)
    requests = [
        request("r1", model="gpt-5", provider="openai", uncached_input_tokens=100, output_tokens=10),
        request("r2", model="claude-sonnet-4-6", provider="anthropic", uncached_input_tokens=200,
                output_tokens=20),
    ]
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(requests=requests)), db_path=db, now_utc=NOW
    )
    roles = {(m["model"], m["provider"], m["api_calls"]) for m in stats["models"]["by_model_role"]}
    assert ("gpt-5", "openai", 1) in roles
    assert ("claude-sonnet-4-6", "anthropic", 1) in roles
    assert stats["tokens"]["direct"]["api_calls"] == 2


# ---------------------------------------------------------------------------
# 5. resumed session: DB history + live (queued) tail
# ---------------------------------------------------------------------------


def test_resumed_session_merges_db_history_and_live_tail(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 5000, model="gpt-5", billing_provider="openai",
                api_call_count=1, title="Resumed")
    add_usage(conn, session_id="s1", model="gpt-5", billing_provider="openai",
              input_tokens=1000, output_tokens=100, cache_read_tokens=200,
              actual_cost_usd=0.01, estimated_cost_usd=0.01, cost_status="actual")
    conn.commit()
    conn.close()

    pending_kwargs = {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_tokens": 50,
        "cache_write_tokens": 0,
        "reasoning_tokens": 5,
        "model": "claude-sonnet-4-6",
        "billing_provider": "anthropic",
        "estimated_cost_usd": 0.02,
        "cost_status": "estimated",
        "api_call_count": 1,
        "task": "",
    }
    store = FakeStore(db, queue=[("s1", pending_kwargs)])
    snap = snapshot(
        session_started_utc=NOW - 60,
        turns=[turn(start=NOW - 55, end=None, status="running", duration_s=55.0)],
        requests=[request("r-new", model="claude-sonnet-4-6", provider="anthropic",
                          uncached_input_tokens=100, cache_read_tokens=50, output_tokens=20,
                          reasoning_tokens=5)],
        children=[],
    )
    stats = collect_session_stats("s1", agent=FakeAgent(snap), session_db=store, now_utc=NOW)

    direct = stats["tokens"]["direct"]
    assert direct["uncached_input_tokens"] == 1100  # 1000 history + 100 queued tail
    assert direct["cache_read_tokens"] == 250
    assert direct["output_tokens"] == 120
    assert direct["reasoning_tokens"] == 5
    assert direct["api_calls"] == 2
    assert direct["total_tokens"] == 1100 + 250 + 120

    assert stats["session"]["resumed"] is True
    assert stats["session"]["legacy_historical"] is False
    assert stats["last_turn"]["duration_s"] == pytest.approx(55.0)
    assert stats["timings"]["request_latency"]["count"] == 1
    assert stats["tokens"]["cost"]["direct"]["status"] == "mixed"
    assert stats["tokens"]["cost"]["direct"]["actual_usd"] == pytest.approx(0.01)
    assert stats["tokens"]["cost"]["direct"]["estimated_usd"] == pytest.approx(0.02)

    models = {(m["model"], m["provider"]): m["api_calls"] for m in stats["models"]["by_model_role"]}
    assert models[("gpt-5", "openai")] == 1
    assert models[("claude-sonnet-4-6", "anthropic")] == 1


def test_resumed_session_does_not_double_count_flushed_deltas(tmp_path):
    """When the queue is empty, the DB already includes every live call this process made."""
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 5000, api_call_count=2)
    add_usage(conn, session_id="s1", input_tokens=1000, output_tokens=100, api_call_count=2,
              actual_cost_usd=0.01, cost_status="actual")
    conn.commit()
    conn.close()
    store = FakeStore(db, queue=[])
    snap = snapshot(
        session_started_utc=NOW - 50,
        requests=[request("r1", uncached_input_tokens=1000, output_tokens=100,
                          generation_s=5.0, latency_s=6.0)],
    )
    stats = collect_session_stats("s1", agent=FakeAgent(snap), session_db=store, now_utc=NOW)
    assert stats["tokens"]["direct"]["uncached_input_tokens"] == 1000
    assert stats["tokens"]["direct"]["api_calls"] == 2
    assert stats["timings"]["streaming_output_tok_per_s"] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# 6. legacy schema and missing data
# ---------------------------------------------------------------------------


def test_legacy_schema_without_usage_table_or_newer_columns(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            source TEXT,
            model TEXT,
            started_at REAL,
            ended_at REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            billing_provider TEXT,
            api_call_count INTEGER,
            tool_call_count INTEGER,
            message_count INTEGER
        );
        """
    )
    conn.execute(
        "INSERT INTO sessions (id, source, model, started_at, ended_at, input_tokens, output_tokens, "
        "billing_provider, api_call_count, tool_call_count, message_count) "
        "VALUES ('s1', 'local', 'gpt-4o', ?, ?, 1200, 300, 'openai', 3, 7, 4)",
        (NOW - 900, NOW - 100),
    )
    conn.commit()
    conn.close()

    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)
    assert stats["tokens"]["direct"]["uncached_input_tokens"] == 1200
    assert stats["tokens"]["direct"]["output_tokens"] == 300
    assert stats["tokens"]["direct"]["cache_read_tokens"] == 0
    assert stats["tokens"]["direct"]["api_calls"] == 3
    assert stats["session"]["legacy_historical"] is True
    assert stats["session"]["turn_count"] == 4
    assert stats["session"]["tool_calls"] == 7

    # Historical DB-only sessions must not fabricate timing zeroes.
    assert stats["timings"]["ttfc"] is None
    assert stats["timings"]["ttft"] is None
    assert stats["timings"]["generation_duration"] is None
    assert stats["timings"]["stall_count"] is None
    assert stats["timings"]["streaming_output_tok_per_s"] is None
    assert stats["timings"]["e2e_output_tok_per_s"] is None
    assert stats["timings"]["turn_duration"] is None
    assert stats["session"]["active_wall_s"] is None
    assert stats["session"]["user_idle_s"] is None
    assert stats["tools"]["wall_time_s"] is None
    assert stats["tools"]["aggregate_time_s"] is None
    assert stats["tools"]["latency"] is None
    assert stats["tools"]["historical_unmeasured_calls"] == 7
    assert stats["children"]["aggregate_execution_s"] is None
    assert stats["children"]["time_to_first_delegation_s"] is None
    assert stats["last_turn"] is None

    # Unknown cost is unknown, never a fabricated $0.00.
    assert stats["tokens"]["cost"]["direct"] == {
        "actual_usd": None,
        "estimated_usd": None,
        "display_usd": None,
        "status": "unknown",
    }


def test_empty_model_usage_table_falls_back_to_sessions_aggregate(tmp_path):
    db = make_db(tmp_path)  # session_model_usage exists but stays empty
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 300, input_tokens=400, output_tokens=40,
                cache_read_tokens=60, api_call_count=2, tool_call_count=1)
    conn.commit()
    conn.close()
    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)
    assert stats["tokens"]["direct"]["uncached_input_tokens"] == 400
    assert stats["tokens"]["direct"]["cache_read_tokens"] == 60
    assert stats["tokens"]["direct"]["api_calls"] == 2


def test_model_usage_with_legacy_missing_columns(tmp_path):
    db = tmp_path / "legacy_projection.db"
    conn = sqlite3.connect(db)
    conn.executescript(_SESSIONS_DDL)
    conn.execute(
        """
        CREATE TABLE session_model_usage (
            session_id TEXT NOT NULL,
            model TEXT NOT NULL,
            billing_provider TEXT NOT NULL DEFAULT '',
            task TEXT NOT NULL DEFAULT '',
            api_call_count INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    add_session(conn, id="s1", started_at=NOW - 200)
    conn.execute(
        "INSERT INTO session_model_usage (session_id, model, billing_provider, task, "
        "api_call_count, input_tokens, output_tokens) VALUES ('s1','gpt-4o','openai','',3,700,80)"
    )
    conn.commit()
    conn.close()
    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)
    bucket = stats["tokens"]["direct"]
    assert bucket["uncached_input_tokens"] == 700
    assert bucket["output_tokens"] == 80
    assert bucket["cache_read_tokens"] == 0
    assert bucket["reasoning_tokens"] is None
    assert bucket["api_calls"] == 3
    assert stats["tokens"]["cost"]["direct"]["status"] == "unknown"


def test_missing_database_is_graceful_and_not_created(tmp_path):
    missing = tmp_path / "does-not-exist" / "state.db"
    req = request(uncached_input_tokens=10, output_tokens=2, generation_s=2.0, latency_s=3.0)
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(requests=[req])), db_path=missing, now_utc=NOW
    )
    assert not missing.exists()
    assert stats["tokens"]["direct"]["total_tokens"] == 12
    assert stats["session"]["legacy_historical"] is False
    assert stats["timings"]["streaming_output_tok_per_s"] == pytest.approx(1.0)


def test_db_path_resolves_from_session_db(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", input_tokens=90, output_tokens=9, api_call_count=1)
    conn.commit()
    conn.close()
    store = FakeStore(db, queue=[])
    stats = collect_session_stats("s1", session_db=store, now_utc=NOW)
    assert stats["session"]["session_id"] == "s1"
    assert stats["tokens"]["direct"]["total_tokens"] == 99


def test_db_path_resolves_from_hermes_home(tmp_path, monkeypatch):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", input_tokens=40, output_tokens=4, api_call_count=1)
    conn.commit()
    conn.close()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    stats = collect_session_stats("s1", now_utc=NOW)
    assert stats["tokens"]["direct"]["total_tokens"] == 44


def test_agent_counters_fallback_without_telemetry(tmp_path):
    db = tmp_path / "none.db"
    agent = FakeAgent(
        {},
        session_api_calls=3,
        session_input_tokens=500,
        session_output_tokens=50,
        session_cache_read_tokens=100,
        session_cache_write_tokens=10,
        session_reasoning_tokens=7,
        session_estimated_cost_usd=0.004,
        session_cost_status="estimated",
        session_cost_source="official_docs_snapshot",
    )
    stats = collect_session_stats("s1", agent=agent, db_path=db, now_utc=NOW)
    bucket = stats["tokens"]["direct"]
    assert bucket["input_tokens"] == 610
    assert bucket["output_tokens"] == 50
    assert bucket["api_calls"] == 3
    assert stats["tokens"]["cost"]["direct"]["estimated_usd"] == pytest.approx(0.004)
    assert stats["session"]["started_at_utc"] is None


def test_database_file_is_opened_read_only(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1")
    add_usage(conn, session_id="s1", input_tokens=10, output_tokens=1)
    conn.commit()
    conn.close()
    before = (db.stat().st_size, db.stat().st_mtime_ns, db.read_bytes())
    collect_session_stats("s1", db_path=db, now_utc=NOW)
    after = (db.stat().st_size, db.stat().st_mtime_ns, db.read_bytes())
    assert after == before
    # No write-ahead log or shared-memory sidecar is created by a read.
    assert not (tmp_path / "state.db-wal").exists()


# ---------------------------------------------------------------------------
# 7. billing provenance
# ---------------------------------------------------------------------------


def test_billing_provenance_actual_estimated_included_unknown(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 500, pricing_version="pricing-v1",
                cost_source="official_docs_snapshot")
    add_usage(conn, session_id="s1", model="gpt-5", billing_provider="openai",
              input_tokens=100, output_tokens=10, actual_cost_usd=0.05, estimated_cost_usd=0.05,
              cost_status="actual", cost_source="provider_cost_api")
    add_usage(conn, session_id="s1", model="gpt-5", billing_provider="openai",
              input_tokens=200, output_tokens=20, actual_cost_usd=0.0, estimated_cost_usd=0.02,
              cost_status="estimated", cost_source="official_docs_snapshot")
    add_usage(conn, session_id="s1", task="title_generation", model="gpt-5-nano",
              billing_provider="openai", billing_mode="subscription_included",
              input_tokens=50, output_tokens=5, actual_cost_usd=0.0, estimated_cost_usd=0.0,
              cost_status="included")
    add_usage(conn, session_id="s1", task="compression", model="gpt-5-nano",
              billing_provider="openai", input_tokens=10, output_tokens=1,
              actual_cost_usd=0.0, estimated_cost_usd=0.0, cost_status=None)
    conn.commit()
    conn.close()

    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)
    direct = stats["tokens"]["cost"]["direct"]
    assert direct["status"] == "mixed"
    assert direct["actual_usd"] == pytest.approx(0.05)
    assert direct["estimated_usd"] == pytest.approx(0.02)
    assert direct["display_usd"] == pytest.approx(0.07)

    aux = stats["tokens"]["cost"]["auxiliary"]
    assert aux["status"] == "mixed"  # included + truly unknown row
    assert aux["display_usd"] == pytest.approx(0.0)
    assert aux["actual_usd"] is None

    assert stats["tokens"]["cost"]["pricing_version"] == "pricing-v1"
    assert stats["tokens"]["cost"]["cost_source"] == "official_docs_snapshot"


def test_included_only_cost_is_known_zero(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", billing_mode="subscription_included")
    add_usage(conn, session_id="s1", billing_mode="subscription_included",
              input_tokens=10, output_tokens=1, cost_status="included")
    conn.commit()
    conn.close()
    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)
    cost = stats["tokens"]["cost"]["direct"]
    assert cost["status"] == "included"
    assert cost["display_usd"] == 0.0
    assert stats["session"]["billing_mode"] == "subscription"


# ---------------------------------------------------------------------------
# 8. throughput compatibility
# ---------------------------------------------------------------------------


def test_throughput_requires_positive_output_and_duration(tmp_path):
    db = make_db(tmp_path, full=False)
    requests = [
        request("r1", output_tokens=100, generation_s=10.0, latency_s=20.0),
        request("r2", output_tokens=0, generation_s=5.0, latency_s=5.0),
        request("r3", output_tokens=50, generation_s=None, latency_s=0.0),
        request("r4", streaming=False, output_tokens=200, generation_s=10.0, latency_s=20.0),
        request("r5", streaming=False, output_tokens=50, generation_s=10.0, latency_s=25.0),
    ]
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(requests=requests)), db_path=db, now_utc=NOW
    )
    # Streaming: only r1 (r4 is not streaming, r2 has 0 output, r3 has no generation).
    assert stats["timings"]["compatible_streaming_requests"] == 1
    assert stats["timings"]["streaming_output_tok_per_s"] == pytest.approx(10.0)
    # E2E: r1 + r4 + r5 (positive output and latency); r3 latency 0 excluded.
    assert stats["timings"]["compatible_e2e_requests"] == 3
    assert stats["timings"]["e2e_output_tok_per_s"] == pytest.approx((100 + 200 + 50) / (20 + 20 + 25))


def test_stall_and_gap_aggregation(tmp_path):
    db = make_db(tmp_path, full=False)
    requests = [
        request("r1", stall_count=2, max_inter_chunk_gap_s=2.5, inter_chunk_gaps_s=[0.1, 2.5]),
        request("r2", stall_count=1, max_inter_chunk_gap_s=3.0, inter_chunk_gaps_s=[3.0]),
    ]
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(requests=requests)), db_path=db, now_utc=NOW
    )
    assert stats["timings"]["stall_count"] == 3
    assert stats["timings"]["max_inter_chunk_gap_s"] == pytest.approx(3.0)
    assert stats["timings"]["inter_chunk_gap"]["count"] == 3


# ---------------------------------------------------------------------------
# 9. tools wall vs aggregate
# ---------------------------------------------------------------------------


def test_tool_wall_vs_aggregate_concurrency(tmp_path):
    db = make_db(tmp_path, full=False)
    tools = [
        {"tool_call_id": "a", "turn_id": "t1", "tool_name": "shell", "started_at_utc": NOW - 20,
         "ended_at_utc": NOW - 10, "start_mono": 0.0, "end_mono": 10.0, "duration_s": 10.0,
         "status": "ok", "is_error": False},
        {"tool_call_id": "b", "turn_id": "t1", "tool_name": "read_file", "started_at_utc": NOW - 15,
         "ended_at_utc": NOW - 5, "start_mono": 5.0, "end_mono": 15.0, "duration_s": 10.0,
         "status": "ok", "is_error": False},
        {"tool_call_id": "c", "turn_id": "t1", "tool_name": "shell", "started_at_utc": NOW - 10,
         "ended_at_utc": NOW, "start_mono": 10.0, "end_mono": 20.0, "duration_s": 10.0,
         "status": "error", "is_error": True},
    ]
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(tools=tools)), db_path=db, now_utc=NOW
    )
    section = stats["tools"]
    assert section["total_calls"] == 3
    assert section["measured_calls"] == 3
    assert section["aggregate_time_s"] == pytest.approx(30.0)
    assert section["wall_time_s"] == pytest.approx(20.0)
    assert section["peak_concurrency"] == 2
    assert section["total_failures"] == 1
    assert section["by_tool"][0]["tool_name"] == "shell"
    assert section["by_tool"][0]["aggregate_time_s"] == pytest.approx(20.0)
    assert section["by_tool"][0]["failure_rate"] == pytest.approx(0.5)


def _tool_record(index: int, *, timed: bool = True) -> dict:
    """A live tool record; ``timed=False`` omits the duration the way an untimed call does."""
    record = {
        "tool_call_id": f"c{index}",
        "turn_id": "t1",
        "tool_name": "shell",
        "started_at_utc": NOW - 30,
        "ended_at_utc": NOW - 20,
        "start_mono": float(index),
        "end_mono": float(index) + 1.0,
        "status": "ok",
        "is_error": False,
    }
    if timed:
        record["duration_s"] = 1.0
    return record


def test_untimed_live_tool_records_are_not_double_counted(tmp_path):
    # Regression: 86 live records (17 timed, 69 untimed) with db tool_call_count=86 used to
    # report 155 calls, because only the timed subset was deduped against the DB total.
    db = make_db(tmp_path, full=False)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", tool_call_count=86)
    conn.commit()
    conn.close()

    tools = [_tool_record(i, timed=i < 17) for i in range(86)]
    section = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(tools=tools)), db_path=db, now_utc=NOW
    )["tools"]

    assert section["total_calls"] == 86
    assert section["measured_calls"] == 17
    assert section["historical_unmeasured_calls"] == 0
    assert sum(entry["calls"] for entry in section["by_tool"]) == 86


def test_live_tail_shorter_than_db_counts_only_the_remainder_as_historical(tmp_path):
    # A resumed session (or a pruned live deque) shows a live tail; the calls not in the
    # live list are historical, and the ones present must not be added twice.
    db = make_db(tmp_path, full=False)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", tool_call_count=500)
    conn.commit()
    conn.close()

    tools = [_tool_record(i) for i in range(100)]
    section = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(tools=tools)), db_path=db, now_utc=NOW
    )["tools"]

    assert section["total_calls"] == 500
    assert section["measured_calls"] == 100
    assert section["historical_unmeasured_calls"] == 400


def test_all_untimed_live_tool_records_do_not_double_count(tmp_path):
    # measured == 0 used to take max(0, db) as "historical" and add every live record on top.
    db = make_db(tmp_path, full=False)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", tool_call_count=12)
    conn.commit()
    conn.close()

    tools = [_tool_record(i, timed=False) for i in range(12)]
    section = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(tools=tools)), db_path=db, now_utc=NOW
    )["tools"]

    assert section["total_calls"] == 12
    assert section["measured_calls"] == 0
    assert section["historical_unmeasured_calls"] == 0


# ---------------------------------------------------------------------------
# 10. active wall union / idle
# ---------------------------------------------------------------------------


def test_active_wall_union_and_user_idle(tmp_path):
    db = make_db(tmp_path, full=False)
    turns = [
        turn("t1", start=NOW - 80, end=NOW - 40, duration_s=40.0),
        turn("t2", start=NOW - 50, end=NOW - 10, duration_s=40.0),
    ]
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(turns=turns)), db_path=db, now_utc=NOW
    )
    # Union of [-80,-40] and [-50,-10] is 70s, not the 80s aggregate.
    assert stats["session"]["active_wall_s"] == pytest.approx(70.0)
    assert stats["session"]["session_age_s"] == pytest.approx(90.0)
    assert stats["session"]["user_idle_s"] == pytest.approx(20.0)
    assert stats["timings"]["turn_duration"]["sum"] == pytest.approx(80.0)


# ---------------------------------------------------------------------------
# 11. first delegation timing (live + DB) and warning
# ---------------------------------------------------------------------------


def test_first_delegation_timing_from_telemetry_and_warning(tmp_path):
    db = make_db(tmp_path)
    snap = snapshot(
        session_started_utc=NOW - 400,
        turns=[turn(start=NOW - 350, end=None, status="running", duration_s=350.0)],
        requests=[request("r1", started_at_utc=NOW - 300, latency_s=5.0)],
        children=[child(0, start=NOW - 180, end=NOW - 60, dispatched_at_utc=NOW - 200)],
    )
    stats = collect_session_stats("s1", agent=FakeAgent(snap), db_path=db, now_utc=NOW)
    kids = stats["children"]
    assert kids["time_to_first_delegation_s"] == pytest.approx(200.0)  # -(200) from start 400
    assert kids["turn_to_first_delegation_s"] == pytest.approx(150.0)  # turn start 350
    assert any("late first delegation" in warning for warning in kids["orchestration_warnings"])


def test_first_delegation_timing_from_async_delegations_db(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 100, ended_at=NOW - 40)
    conn.execute(
        "INSERT INTO async_delegations (delegation_id, origin_session, parent_session_id, state, "
        "dispatched_at, completed_at) VALUES ('dg1', 's1', 's1', 'completed', ?, ?)",
        (NOW - 60, NOW - 40),
    )
    conn.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES ('s1','user','hi',?)",
                 (NOW - 70,))
    conn.commit()
    conn.close()

    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)
    kids = stats["children"]
    assert kids["time_to_first_delegation_s"] == pytest.approx(40.0)
    assert kids["turn_to_first_delegation_s"] == pytest.approx(10.0)
    assert kids["total_children"] == 1
    assert kids["aggregate_execution_s"] == pytest.approx(20.0)
    assert kids["workers"][0]["child_session_id"] is None  # task_json carries no child session id
    assert not kids["orchestration_warnings"]


def test_no_delegation_is_none_not_zero(tmp_path):
    db = make_db(tmp_path)
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(turns=[turn()])), db_path=db, now_utc=NOW
    )
    assert stats["children"]["time_to_first_delegation_s"] is None
    assert stats["children"]["turn_to_first_delegation_s"] is None


def test_immediate_first_delegation_is_real_zero(tmp_path):
    db = make_db(tmp_path)
    start = NOW - 100
    snap = snapshot(
        session_started_utc=start,
        turns=[turn(start=start, end=None, status="running", duration_s=100.0)],
        children=[child(0, start=start, end=start + 10, dispatched_at_utc=start)],
    )
    stats = collect_session_stats("s1", agent=FakeAgent(snap), db_path=db, now_utc=NOW)
    assert stats["children"]["time_to_first_delegation_s"] == 0.0
    assert stats["children"]["turn_to_first_delegation_s"] == 0.0


def test_high_pre_delegation_api_calls_warn(tmp_path):
    db = make_db(tmp_path)
    start = NOW - 100
    requests = [
        request(f"r{i}", started_at_utc=start + i)
        for i in range(12)
    ]
    snap = snapshot(
        session_started_utc=start,
        turns=[turn(start=start, end=None, status="running", duration_s=100.0)],
        requests=requests,
        children=[child(0, start=start + 30, end=start + 40, dispatched_at_utc=start + 30)],
    )
    stats = collect_session_stats("s1", agent=FakeAgent(snap), db_path=db, now_utc=NOW)
    kids = stats["children"]
    assert kids["time_to_first_delegation_s"] == pytest.approx(30.0)
    assert kids["turn_to_first_delegation_s"] == pytest.approx(30.0)
    assert any("late first delegation" in w for w in kids["orchestration_warnings"])
    assert any("12 coordinator API calls" in w for w in kids["orchestration_warnings"])


# ---------------------------------------------------------------------------
# 12. JSON round-trip / NaN safety
# ---------------------------------------------------------------------------


def test_json_round_trip_without_nan_or_inf(tmp_path):
    db = make_db(tmp_path)
    nan = float("nan")
    inf = float("inf")
    snap = snapshot(
        turns=[turn(duration_s=nan, runtime_overhead_s=inf)],
        requests=[
            request(
                "r1",
                latency_s=nan,
                generation_s=inf,
                ttfc_s=nan,
                ttft_s=inf,
                output_tokens=10,
                uncached_input_tokens=5,
                inter_chunk_gaps_s=[nan, inf, 0.5],
            )
        ],
        children=[child(0, start=NOW - 60, end=NOW - 50, duration_s=nan)],
    )
    stats = collect_session_stats("s1", agent=FakeAgent(snap), db_path=db, now_utc=NOW)
    text = json.dumps(stats, allow_nan=False, ensure_ascii=False)
    loaded = json.loads(text)
    assert loaded == stats
    assert stats["timings"]["request_latency"] is None
    assert stats["timings"]["generation_duration"] is None
    assert stats["timings"]["ttfc"] is None
    assert stats["timings"]["inter_chunk_gap"]["count"] == 1
    assert stats["tokens"]["direct"]["total_tokens"] == 15


def test_schema_version_and_generated_at(tmp_path):
    db = tmp_path / "none.db"
    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)
    assert stats["schema_version"] == "hermes.cli_stats.v1"
    assert stats["generated_at_utc"] == "2023-11-14T22:13:20Z"
    assert stats["session"]["session_age_s"] is None


def test_snapshot_level_first_delegation_timings(tmp_path):
    db = make_db(tmp_path)
    snap = snapshot(
        session_started_utc=NOW - 400,
        time_to_first_delegation_s=300.0,
        turn_to_first_delegation_s=100.0,
        turns=[turn(start=NOW - 350, end=None, status="running", duration_s=350.0)],
    )
    stats = collect_session_stats("s1", agent=FakeAgent(snap), db_path=db, now_utc=NOW)
    kids = stats["children"]
    assert kids["time_to_first_delegation_s"] == pytest.approx(300.0)
    assert kids["turn_to_first_delegation_s"] == pytest.approx(100.0)
    assert any("late first delegation" in w for w in kids["orchestration_warnings"])


def test_payload_shape_matches_contract(tmp_path):
    db = make_db(tmp_path, full=False)
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(requests=[request()])), db_path=db, now_utc=NOW
    )
    assert set(stats) == {
        "schema_version", "generated_at_utc", "session", "last_turn", "timings",
        "tokens", "tools", "models", "children", "debug",
    }
    assert set(stats["session"]) == {
        "session_id", "title", "source", "profile", "model", "provider", "billing_mode",
        "started_at_utc", "ended_at_utc", "session_age_s", "active_wall_s", "user_idle_s",
        "turn_count", "completed_turns", "failed_turns", "interrupted_turns", "api_calls",
        "tool_calls", "agent_running", "resumed", "legacy_historical",
    }
    assert set(stats["timings"]) == {
        "turn_duration", "request_latency", "ttfc", "ttft", "generation_duration",
        "inter_chunk_gap", "compression_duration", "stall_count", "stall_threshold_s",
        "max_inter_chunk_gap_s", "streaming_output_tok_per_s", "e2e_output_tok_per_s",
        "compatible_streaming_requests", "compatible_e2e_requests", "runtime_overhead_s",
    }
    assert set(stats["tokens"]) == {
        "direct", "auxiliary", "delegated", "inclusive", "by_aux_task", "context",
        "compression", "cost",
    }
    assert set(stats["tokens"]["cost"]) == {
        "direct", "auxiliary", "delegated", "inclusive", "pricing_version", "cost_source",
    }
    assert set(stats["children"]) >= {
        "total_children", "outcomes", "aggregate_execution_s", "wall_time_s",
        "peak_concurrency", "effective_parallelism", "queue_wait", "startup_overhead",
        "task_duration", "time_to_first_delegation_s", "turn_to_first_delegation_s",
        "coordinator_vs_delegated", "orchestration_warnings", "workers",
    }
    assert set(stats["tools"]) == {
        "total_calls", "measured_calls", "historical_unmeasured_calls", "total_failures",
        "wall_time_s", "aggregate_time_s", "peak_concurrency", "concurrency_factor",
        "latency", "by_tool",
    }
    assert set(stats["debug"]) == {"summary", "requests", "events"}


# ---------------------------------------------------------------------------
# 13. missing-value semantics for requests and children
# ---------------------------------------------------------------------------


def test_unmeasured_request_durations_are_none(tmp_path):
    db = make_db(tmp_path, full=False)
    req = request("r1", ttfc_s=None, ttft_s=None, generation_s=None, latency_s=None,
                  max_inter_chunk_gap_s=None, output_tokens=10, uncached_input_tokens=10)
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(requests=[req])), db_path=db, now_utc=NOW
    )
    assert stats["timings"]["request_latency"] is None
    assert stats["timings"]["ttfc"] is None
    assert stats["timings"]["ttft"] is None
    assert stats["timings"]["generation_duration"] is None
    assert stats["timings"]["streaming_output_tok_per_s"] is None
    assert stats["timings"]["e2e_output_tok_per_s"] is None
    assert stats["timings"]["stall_count"] == 0  # measured request, zero stalls
    assert stats["tokens"]["direct"]["total_tokens"] == 20


def test_no_agent_no_db_returns_empty_but_valid(tmp_path):
    stats = collect_session_stats(None, db_path=tmp_path / "none.db", now_utc=NOW)
    assert stats["session"]["session_id"] is None
    assert stats["tokens"]["inclusive"]["available"] is False
    assert stats["tokens"]["inclusive"]["total_tokens"] is None
    assert stats["tokens"]["cost"]["inclusive"]["status"] == "unknown"
    assert stats["tokens"]["cost"]["inclusive"]["display_usd"] is None
    json.dumps(stats, allow_nan=False)


# ---------------------------------------------------------------------------
# 14. delegated child truncation (max_iterations) visibility
# ---------------------------------------------------------------------------


def test_truncated_child_surfaces_outcome_warning_and_worker_flag(tmp_path):
    db = make_db(tmp_path)
    truncated = child(
        0, start=NOW - 60, end=NOW - 50, status="completed",
        exit_reason="max_iterations", truncated=True,
    )
    finished = child(1, start=NOW - 50, end=NOW - 40, exit_reason="completed")
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(children=[truncated, finished])), db_path=db, now_utc=NOW
    )
    kids = stats["children"]
    assert kids["total_children"] == 2
    assert kids["outcomes"]["completed"] == 2
    assert kids["outcomes"]["truncated"] == 1
    assert any("max_iterations" in warning for warning in kids["orchestration_warnings"])

    workers = {worker["child_session_id"]: worker for worker in kids["workers"]}
    assert workers["child-0"]["exit_reason"] == "max_iterations"
    assert workers["child-0"]["truncated"] is True
    assert workers["child-1"]["truncated"] is False

    from hermes_cli.stats_render import render_stats

    text = render_stats(stats, "children", width=120)
    assert "truncated 1 (max_iterations)" in text
    assert "[truncated: max_iterations]" in text


# ---------------------------------------------------------------------------
# 15. GatewaySessionStore (production CLI) db_path resolution — R1
# ---------------------------------------------------------------------------


class _OfflineGatewayConnection:
    final = False

    def call(self, *_a, **_k):
        raise RuntimeError("gateway offline in test")


class _PathOnlyStore:
    """A store that exposes a real path but no readable token queue (R2 shape)."""

    def __init__(self, db_path: Path):
        self.db_path = db_path


def _add_last_seen_column(db: Path) -> None:
    conn = sqlite3.connect(db)
    conn.execute("ALTER TABLE session_model_usage ADD COLUMN last_seen REAL")
    conn.commit()
    conn.close()


def test_resolve_db_path_falls_through_gateway_store_refusal(tmp_path, monkeypatch):
    from hermes_cli.gateway_session_store import GatewaySessionStore

    db = make_db(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = GatewaySessionStore(connection=_OfflineGatewayConnection())

    # The store's __getattr__ returns a refusal closure; resolution must ignore it and land on
    # $HERMES_HOME/state.db instead of bailing out to None.
    assert _resolve_db_path(None, store, None) == db
    assert _resolve_db_path(None, None, FakeAgent({}, _session_db=store)) == db


def test_collect_with_gateway_store_reads_persisted_rows(tmp_path, monkeypatch):
    from hermes_cli.gateway_session_store import GatewaySessionStore

    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", title="persisted title", input_tokens=1000, output_tokens=100,
                api_call_count=1)
    add_usage(conn, session_id="s1", input_tokens=1000, output_tokens=100,
              estimated_cost_usd=0.01, cost_status="estimated")
    conn.commit()
    conn.close()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = GatewaySessionStore(connection=_OfflineGatewayConnection())

    stats = collect_session_stats("s1", session_db=store, now_utc=NOW)
    assert stats["session"]["title"] == "persisted title"
    assert stats["tokens"]["direct"]["uncached_input_tokens"] == 1000
    assert stats["tokens"]["direct"]["api_calls"] == 1


# ---------------------------------------------------------------------------
# 16. queue-unreadable reconciliation: flushed DB + live ring is never 2x — R2
# ---------------------------------------------------------------------------


def test_unreadable_queue_flushed_db_and_live_ring_count_once(tmp_path):
    db = make_db(tmp_path)
    _add_last_seen_column(db)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 5000, title="resumed", api_call_count=1)
    add_usage(conn, session_id="s1", input_tokens=1000, output_tokens=100,
              estimated_cost_usd=0.01, cost_status="estimated", last_seen=NOW - 5)
    conn.commit()
    conn.close()

    # Same one call already flushed; the live ring still remembers it.
    snap = snapshot(requests=[request("r1", uncached_input_tokens=1000, output_tokens=100,
                                      started_at_utc=NOW - 90, ended_at_utc=NOW - 80)])
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snap), session_db=_PathOnlyStore(db), now_utc=NOW
    )
    direct = stats["tokens"]["direct"]
    assert direct["api_calls"] == 1
    assert direct["uncached_input_tokens"] == 1000
    assert direct["output_tokens"] == 100
    assert stats["tokens"]["cost"]["direct"]["estimated_usd"] == pytest.approx(0.01)
    assert stats["tokens"]["cost"]["direct"]["status"] == "estimated"


def test_unreadable_queue_resumed_session_adds_only_new_live_tail(tmp_path):
    db = make_db(tmp_path)
    _add_last_seen_column(db)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 5000, api_call_count=1)
    add_usage(conn, session_id="s1", model="gpt-5", billing_provider="openai",
              input_tokens=1000, output_tokens=100, cache_read_tokens=200,
              actual_cost_usd=0.01, cost_status="actual", last_seen=NOW - 4000)
    conn.commit()
    conn.close()

    snap = snapshot(requests=[request(
        "r-new", model="claude-sonnet-4-6", provider="anthropic",
        uncached_input_tokens=100, cache_read_tokens=50, output_tokens=20,
        started_at_utc=NOW - 60, ended_at_utc=NOW - 50,
    )])
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snap), session_db=_PathOnlyStore(db), now_utc=NOW
    )
    direct = stats["tokens"]["direct"]
    assert direct["uncached_input_tokens"] == 1100  # 1000 history + 100 new
    assert direct["cache_read_tokens"] == 250
    assert direct["output_tokens"] == 120
    assert direct["api_calls"] == 2

    models = {(m["model"], m["provider"]): m["api_calls"] for m in stats["models"]["by_model_role"]}
    assert models[("gpt-5", "openai")] == 1
    assert models[("claude-sonnet-4-6", "anthropic")] == 1


def test_unreadable_queue_legacy_db_without_timestamps_never_doubles(tmp_path):
    # No last_seen / write stamps: the fallback must add only the live surplus over the DB.
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=1000.0, title="legacy")
    add_usage(conn, session_id="s1", input_tokens=1000, output_tokens=100,
              estimated_cost_usd=0.01, cost_status="estimated")
    conn.commit()
    conn.close()

    snap = snapshot(requests=[request("r1", uncached_input_tokens=1000, output_tokens=100,
                                      started_at_utc=NOW - 90, ended_at_utc=NOW - 80)])
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snap), session_db=_PathOnlyStore(db), now_utc=NOW
    )
    direct = stats["tokens"]["direct"]
    assert direct["api_calls"] == 1
    assert direct["uncached_input_tokens"] == 1000
    assert stats["tokens"]["cost"]["direct"]["estimated_usd"] == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# 17. in-memory delegated children roll up exactly once — A1
# ---------------------------------------------------------------------------


_CHILD_TOKENS = {
    "available": True,
    "api_calls": 2,
    "input_tokens": 1000,
    "uncached_input_tokens": 300,
    "cache_read_tokens": 700,
    "cache_write_tokens": 0,
    "output_tokens": 100,
    "reasoning_tokens": 10,
    "total_tokens": 1100,
    "cache_hit_rate": 0.7,
}


def test_in_memory_child_tokens_fold_into_delegated_bucket(tmp_path):
    kid = child(0, start=NOW - 60, end=NOW - 50, api_calls=2, tokens=dict(_CHILD_TOKENS),
                estimated_cost_usd=0.02, cost_status="estimated")
    stats = collect_session_stats(
        "s1",
        agent=FakeAgent(snapshot(children=[kid])),
        db_path=tmp_path / "absent.db",
        now_utc=NOW,
    )
    delegated = stats["tokens"]["delegated"]
    assert delegated["available"] is True
    assert delegated["input_tokens"] == 1000
    assert delegated["uncached_input_tokens"] == 300
    assert delegated["cache_read_tokens"] == 700
    assert delegated["output_tokens"] == 100
    assert delegated["api_calls"] == 2
    assert stats["tokens"]["inclusive"]["total_tokens"] == 1100
    assert stats["tokens"]["cost"]["delegated"]["estimated_usd"] == pytest.approx(0.02)
    vs = stats["children"]["coordinator_vs_delegated"]
    assert vs["delegated_tokens"]["total_tokens"] == 1100
    # Only children reported tokens, so all measured tokens are delegated.
    assert vs["delegated_token_share"] == pytest.approx(1.0)


def test_child_already_persisted_is_not_double_counted(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 500)
    add_session(conn, id="d1", parent_session_id="s1", started_at=NOW - 300,
                model_config=json.dumps({"_delegate_from": "s1", "_subagent_id": "sa-0"}))
    add_usage(conn, session_id="d1", model="gpt-5", billing_provider="openai",
              input_tokens=300, cache_read_tokens=700, output_tokens=100, api_call_count=2,
              estimated_cost_usd=0.02, cost_status="estimated")
    conn.commit()
    conn.close()

    kid = child(0, child_session_id="d1", start=NOW - 60, end=NOW - 50, api_calls=2,
                tokens=dict(_CHILD_TOKENS), estimated_cost_usd=0.02, cost_status="estimated")
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(children=[kid])), db_path=db, now_utc=NOW
    )
    delegated = stats["tokens"]["delegated"]
    assert delegated["uncached_input_tokens"] == 300
    assert delegated["cache_read_tokens"] == 700
    assert delegated["api_calls"] == 2
    assert stats["tokens"]["cost"]["delegated"]["estimated_usd"] == pytest.approx(0.02)


def test_unflushed_child_with_session_row_is_added_once(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 500)
    # A child session row exists but its usage never reached session_model_usage.
    add_session(conn, id="d1", parent_session_id="s1", started_at=NOW - 300,
                model_config=json.dumps({"_delegate_from": "s1", "_subagent_id": "sa-0"}))
    conn.commit()
    conn.close()

    kid = child(0, child_session_id="d1", start=NOW - 60, end=NOW - 50, api_calls=2,
                tokens=dict(_CHILD_TOKENS), estimated_cost_usd=0.02, cost_status="estimated")
    stats = collect_session_stats(
        "s1", agent=FakeAgent(snapshot(children=[kid])), db_path=db, now_utc=NOW
    )
    delegated = stats["tokens"]["delegated"]
    assert delegated["uncached_input_tokens"] == 300
    assert delegated["cache_read_tokens"] == 700
    assert delegated["output_tokens"] == 100
    assert delegated["api_calls"] == 2


# ---------------------------------------------------------------------------
# 18. turn count beyond the live ring + historical session honesty — A5 / C2
# ---------------------------------------------------------------------------


def test_turn_count_uses_persisted_history_beyond_live_ring(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 500, message_count=200)
    conn.commit()
    conn.close()

    snap = snapshot(turns=[turn("t1", start=NOW - 90, end=NOW - 30),
                           turn("t2", start=NOW - 30, end=NOW - 10)])
    stats = collect_session_stats("s1", agent=FakeAgent(snap), db_path=db, now_utc=NOW)
    assert stats["session"]["turn_count"] == 200


def _add_history_messages(conn: sqlite3.Connection, session_id: str, turns: int) -> None:
    base = NOW - 1000
    for index in range(turns):
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', 'q', ?)",
            (session_id, base + index * 10),
        )
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'assistant', 'a', ?)",
            (session_id, base + index * 10 + 5),
        )


def test_legacy_historical_turns_count_and_render_without_fake_outcomes(tmp_path):
    from hermes_cli.stats_render import render_stats

    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 900, end_reason="compression")
    _add_history_messages(conn, "s1", 3)
    conn.commit()
    conn.close()

    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)
    session = stats["session"]
    assert session["legacy_historical"] is True
    assert session["turn_count"] == 3
    text = render_stats(stats, "", width=100)
    assert "turns 3" in text
    assert "(0 ok, 0 failed)" not in text


def test_historical_last_turn_ignores_compression_as_exit_reason(tmp_path):
    db = make_db(tmp_path)
    conn = sqlite3.connect(db)
    add_session(conn, id="s1", started_at=NOW - 900, end_reason="compression")
    _add_history_messages(conn, "s1", 2)
    conn.commit()
    conn.close()

    stats = collect_session_stats("s1", db_path=db, now_utc=NOW)
    last_turn = stats["last_turn"]
    assert last_turn["historical"] is True
    assert last_turn["status"] == "completed"
    assert last_turn["exit_reason"] is None
    assert last_turn["ended_at_utc"] is not None
