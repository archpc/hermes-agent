"""Tests for /stats and /tokens: registry, dispatch, rendering, and read-only guarantees.

The surface under test is Package 3 of the CLI session observability work:

* ``hermes_cli/commands.py`` registers ``/stats`` (with its seven views) and ``/tokens``;
* ``cli.py`` + ``hermes_cli/cli_info_mixin.py`` dispatch them with zero LLM calls, zero
  network calls, zero history writes and zero compression triggers -- even mid-turn;
* ``hermes_cli/stats_render.py`` renders all eight outputs adaptively (56-column panes must
  not overflow) and never turns a missing measurement into ``0``/``0.0s``/``$0.00``.

Payload fixtures are hand-built dicts following ``hermes_cli/stats_contract.py`` so these
tests do not depend on the live collector landing first. The collector seam is exercised
through a fake ``hermes_cli.stats_collector`` module installed in ``sys.modules``.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
import pathlib
import re
import sys
import types

import pytest

from hermes_cli.commands import (
    COMMAND_REGISTRY,
    SUBCOMMANDS,
    build_commands,
    gateway_help_lines,
    resolve_command,
)
from hermes_cli.commands_completion import SlashCommandCompleter
from hermes_cli.stats_contract import STATS_SCHEMA_VERSION, STATS_SUBCOMMANDS
from hermes_cli.stats_render import render_stats

RICH_TAG = re.compile(r"\[/?(?:bold|dim|italic|underline|red|green|yellow|blue|magenta|cyan|white|bright_\w+)\]")
UNICODE_DASHES = "\u2012\u2013\u2014\u2015\u2212"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _bucket(**overrides):
    base = {
        "available": True, "api_calls": 6, "input_tokens": 34000,
        "uncached_input_tokens": 12000, "cache_read_tokens": 21000,
        "cache_write_tokens": 1000, "output_tokens": 4200,
        "reasoning_tokens": 800, "total_tokens": 38200, "cache_hit_rate": 0.6176,
    }
    base.update(overrides)
    return base


def _unavailable_bucket(api_calls: int = 0):
    return {
        "available": False, "api_calls": api_calls, "input_tokens": None,
        "uncached_input_tokens": None, "cache_read_tokens": None,
        "cache_write_tokens": None, "output_tokens": None, "reasoning_tokens": None,
        "total_tokens": None, "cache_hit_rate": None,
    }


def _dist(p50: float, p95: float | None = None, count: int = 3, maximum: float | None = None):
    return {"count": count, "min": p50 / 2.0, "p50": p50, "p95": p95 if p95 is not None else p50,
            "max": maximum if maximum is not None else (p95 if p95 is not None else p50),
            "sum": p50 * count}


def sample_payload() -> dict:
    """A fully-populated payload covering every field the renderers read."""
    return {
        "schema_version": STATS_SCHEMA_VERSION,
        "generated_at_utc": "2026-12-01T15:04:05Z",
        "session": {
            "session_id": "sess_abc123def456", "title": "demo", "source": "cli",
            "profile": "default", "model": "claude-sonnet-4.5", "provider": "anthropic",
            "billing_mode": "actual", "started_at_utc": "2026-12-01T14:58:53Z",
            "ended_at_utc": None, "session_age_s": 312.4, "active_wall_s": 301.2,
            "user_idle_s": 11.2, "turn_count": 4, "completed_turns": 3,
            "failed_turns": 1, "interrupted_turns": 0, "api_calls": 9, "tool_calls": 21,
            "agent_running": True, "resumed": False, "legacy_historical": False,
        },
        "last_turn": {
            "turn_id": "turn_9", "status": "completed", "exit_reason": "stop",
            "started_at_utc": "2026-12-01T14:59:00Z", "ended_at_utc": "2026-12-01T14:59:22Z",
            "duration_s": 22.4, "llm_wall_s": 8.4, "tool_wall_s": 5.0,
            "tool_aggregate_s": 7.0, "compression_wall_s": 3.1, "delegation_wall_s": 2.0,
            "backoff_wall_s": 0.0, "runtime_overhead_s": 3.9, "api_calls": 3,
            "retries": 0, "reconnects": 0, "stalls": 0, "tool_calls": 5,
            "tool_failures": 1, "ttfc_s": 0.7, "ttft_s": 1.2, "generation_s": 18.0,
            "output_tok_per_s": 38.4,
            "tokens": _bucket(input_tokens=12340, cache_read_tokens=8000,
                              uncached_input_tokens=4340, cache_write_tokens=0,
                              output_tokens=2100, reasoning_tokens=400,
                              total_tokens=14440, cache_hit_rate=0.6483, api_calls=3),
            "error": None,
        },
        "timings": {
            "turn_duration": _dist(12.0, 22.4, count=4),
            "request_latency": _dist(8.4, 19.2, count=9),
            "ttfc": _dist(0.8, 1.6, count=9),
            "ttft": _dist(1.1, 2.0, count=9),
            "generation_duration": _dist(6.0, 15.0, count=9),
            "inter_chunk_gap": _dist(0.02, 0.3, count=9),
            "compression_duration": _dist(3.2, 5.0, count=2),
            "stall_count": 2, "stall_threshold_s": 2.0, "max_inter_chunk_gap_s": 0.4,
            "streaming_output_tok_per_s": 42.3, "e2e_output_tok_per_s": 30.1,
            "compatible_streaming_requests": 9, "compatible_e2e_requests": 9,
            "runtime_overhead_s": 12.5,
        },
        "tokens": {
            "direct": _bucket(),
            "auxiliary": _bucket(api_calls=3, input_tokens=1900, uncached_input_tokens=1500,
                                 cache_read_tokens=400, cache_write_tokens=0,
                                 output_tokens=200, reasoning_tokens=None,
                                 total_tokens=2100, cache_hit_rate=0.2105),
            "delegated": _bucket(api_calls=6, input_tokens=11000, uncached_input_tokens=9000,
                                 cache_read_tokens=2000, cache_write_tokens=0,
                                 output_tokens=1000, reasoning_tokens=300,
                                 total_tokens=12000, cache_hit_rate=0.1818),
            "inclusive": _bucket(api_calls=15, input_tokens=46900, uncached_input_tokens=22500,
                                 cache_read_tokens=23400, cache_write_tokens=1000,
                                 output_tokens=5400, reasoning_tokens=1100,
                                 total_tokens=52300, cache_hit_rate=0.499),
            "by_aux_task": {
                "compaction": _bucket(api_calls=2, input_tokens=1500, total_tokens=1650),
                "title": _bucket(api_calls=1, input_tokens=400, total_tokens=450),
            },
            "context": {"used_tokens": 51000, "context_length": 200000,
                        "occupancy_pct": 25.5, "remaining_tokens": 149000},
            "compression": {
                "count": 2, "fallback_streak": 0, "ineffective_count": 1,
                "overload_streak": 0, "tokens_before_total": 90000,
                "tokens_after_total": 78000, "tokens_reclaimed_total": 12000,
                "duration": _dist(3.2, 5.0, count=2),
                "events": [
                    {"trigger_source": "auto", "method": "summarize", "status": "ok",
                     "tokens_before": 50000, "tokens_after": 42000,
                     "tokens_reclaimed": 8000, "duration_s": 3.2},
                ],
            },
            "cost": {
                "direct": {"actual_usd": 0.1201, "estimated_usd": 0.12,
                           "display_usd": 0.1201, "status": "actual"},
                "auxiliary": {"actual_usd": None, "estimated_usd": 0.0021,
                              "display_usd": 0.0021, "status": "estimated"},
                "delegated": {"actual_usd": None, "estimated_usd": 0.031,
                              "display_usd": 0.031, "status": "estimated"},
                "inclusive": {"actual_usd": 0.1201, "estimated_usd": 0.1532,
                              "display_usd": 0.1532, "status": "mixed"},
                "pricing_version": "2026-11-01", "cost_source": "models.dev",
            },
        },
        "tools": {
            "total_calls": 21, "measured_calls": 21, "historical_unmeasured_calls": 0,
            "total_failures": 1, "wall_time_s": 8.9, "aggregate_time_s": 12.4,
            "peak_concurrency": 3, "concurrency_factor": 1.3933,
            "latency": _dist(0.12, 1.2, count=21, maximum=3.4),
            "by_tool": [
                {"tool_name": "terminal", "calls": 9, "measured_calls": 9, "failures": 0,
                 "failure_rate": 0.0, "aggregate_time_s": 6.9,
                 "latency": _dist(0.4, 1.9, count=9, maximum=2.4)},
                {"tool_name": "read_file", "calls": 8, "measured_calls": 8, "failures": 1,
                 "failure_rate": 0.125, "aggregate_time_s": 4.2,
                 "latency": _dist(0.1, 0.6, count=8, maximum=1.0)},
                {"tool_name": "write_file", "calls": 4, "measured_calls": 4, "failures": 0,
                 "failure_rate": 0.0, "aggregate_time_s": 1.3,
                 "latency": _dist(0.3, 0.5, count=4)},
            ],
        },
        "models": {
            "by_model_role": [
                {"model": "claude-sonnet-4.5", "provider": "anthropic", "role": "direct",
                 "task": "main", "billing_mode": "actual", "api_calls": 6,
                 "tokens": _bucket(),
                 "cost": {"actual_usd": 0.1201, "estimated_usd": 0.12,
                          "display_usd": 0.1201, "status": "actual", "source": "provider"},
                 "request_latency": _dist(9.1, 19.0, count=6), "ttfc": _dist(0.9, 1.6, count=6),
                 "ttft": _dist(1.2, 2.0, count=6), "streaming_output_tok_per_s": 41.0},
                {"model": "gpt-5-mini", "provider": "openai", "role": "auxiliary",
                 "task": "compaction", "billing_mode": "estimated", "api_calls": 3,
                 "tokens": _bucket(api_calls=3, input_tokens=1900, uncached_input_tokens=1500,
                                   cache_read_tokens=400, cache_write_tokens=0,
                                   output_tokens=200, reasoning_tokens=None,
                                   total_tokens=2100, cache_hit_rate=0.2105),
                 "cost": {"actual_usd": None, "estimated_usd": 0.0021,
                          "display_usd": 0.0021, "status": "estimated",
                          "source": "pricing_table"},
                 "request_latency": _dist(2.2, 3.0, count=3), "ttfc": None,
                 "ttft": _dist(0.5, 0.7, count=3), "streaming_output_tok_per_s": None},
            ]
        },
        "children": {
            "total_children": 3,
            "outcomes": {"completed": 2, "running": 0, "failed": 1, "timeout": 0,
                         "interrupted": 0, "error": 0},
            "aggregate_execution_s": 45.0, "wall_time_s": 20.0, "peak_concurrency": 2,
            "effective_parallelism": 2.25,
            "queue_wait": _dist(0.12, 0.4, count=3, maximum=0.6),
            "startup_overhead": _dist(0.9, 1.4, count=3, maximum=1.6),
            "task_duration": _dist(15.0, 20.0, count=3),
            "time_to_first_delegation_s": 4.2,
            "turn_to_first_delegation_s": 1.8,
            "coordinator_vs_delegated": {
                "coordinator_api_calls": 9, "delegated_api_calls": 6,
                "coordinator_tokens": _bucket(api_calls=9, total_tokens=40300),
                "delegated_tokens": _bucket(api_calls=6, total_tokens=12000),
                "delegated_token_share": 0.2294,
                "coordinator_cost": {"actual_usd": 0.1201, "estimated_usd": 0.1221,
                                     "display_usd": 0.1221, "status": "mixed"},
                "delegated_cost": {"actual_usd": None, "estimated_usd": 0.031,
                                   "display_usd": 0.031, "status": "estimated"},
            },
            "orchestration_warnings": ["worker 2 waited 0.6s in queue before start"],
            "workers": [
                {"subagent_id": "sub_1", "role": "researcher", "model": "claude-sonnet-4.5",
                 "status": "completed", "duration_s": 20.0, "queue_wait_s": 0.1,
                 "startup_overhead_s": 0.8, "api_calls": 2, "tool_calls": 4,
                 "estimated_cost_usd": 0.012, "actual_cost_usd": None, "cost_status": "estimated"},
                {"subagent_id": "sub_2", "role": "writer", "model": "claude-sonnet-4.5",
                 "status": "failed", "duration_s": 15.0, "queue_wait_s": 0.6,
                 "startup_overhead_s": 1.6, "api_calls": 2, "tool_calls": 3,
                 "estimated_cost_usd": 0.019, "actual_cost_usd": None, "cost_status": "estimated"},
            ],
        },
        "debug": {
            "summary": {"requests": 12, "retries": 1, "reconnects": 0, "stalls": 2,
                        "timeouts": 0, "cancellations": 0, "errors": 1, "partial_streams": 1},
            "requests": [
                {"request_id": "req_1", "role": "direct", "model": "claude-sonnet-4.5",
                 "status": "ok", "http_status": 200, "latency_s": 8.4, "ttfc_s": 0.7,
                 "ttft_s": 1.2, "stall_count": 0, "chunk_count": 420,
                 "started_at_utc": 1764605400.0, "error": None},
                {"request_id": "req_2", "role": "auxiliary", "model": "gpt-5-mini",
                 "status": "error", "http_status": 429, "latency_s": 1.9, "ttfc_s": None,
                 "ttft_s": None, "stall_count": 0, "chunk_count": 0,
                 "started_at_utc": 1764605410.0,
                 "error": "rate limited; api_key=sk-abcdef0123456789 retried"},
            ],
            "events": [
                {"timestamp_utc": 1764605412.0, "kind": "retry", "model": "gpt-5-mini",
                 "attempt": 2, "http_status": 429, "duration_s": None,
                 "message": "429 from upstream, backing off 1.5s"},
            ],
        },
    }


def empty_payload() -> dict:
    """A contract-shaped payload with every measurement missing (None), never zero."""
    return {
        "schema_version": STATS_SCHEMA_VERSION,
        "generated_at_utc": "2026-12-01T15:04:05Z",
        "session": {
            "session_id": "sess_empty", "title": None, "source": "cli", "profile": None,
            "model": None, "provider": None, "billing_mode": None, "started_at_utc": None,
            "ended_at_utc": None, "session_age_s": None, "active_wall_s": None,
            "user_idle_s": None, "turn_count": 0, "completed_turns": 0, "failed_turns": 0,
            "interrupted_turns": 0, "api_calls": 0, "tool_calls": 0, "agent_running": False,
            "resumed": False, "legacy_historical": True,
        },
        "last_turn": None,
        "timings": {"request_latency": None, "ttfc": None, "ttft": None,
                    "streaming_output_tok_per_s": None, "e2e_output_tok_per_s": None,
                    "stall_threshold_s": 2.0},
        "tokens": {
            "direct": _unavailable_bucket(), "auxiliary": _unavailable_bucket(),
            "delegated": _unavailable_bucket(), "inclusive": _unavailable_bucket(),
            "by_aux_task": {},
            "context": {"used_tokens": None, "context_length": None,
                        "occupancy_pct": None, "remaining_tokens": None},
            "compression": {"count": 0, "fallback_streak": 0, "ineffective_count": 0,
                            "overload_streak": 0, "tokens_before_total": None,
                            "tokens_after_total": None, "tokens_reclaimed_total": None,
                            "duration": None, "events": []},
            "cost": {},
        },
        "tools": {"total_calls": 0, "measured_calls": 0, "historical_unmeasured_calls": 0,
                  "total_failures": 0, "wall_time_s": None, "aggregate_time_s": None,
                  "peak_concurrency": None, "concurrency_factor": None, "latency": None,
                  "by_tool": []},
        "models": {"by_model_role": []},
        "children": {"total_children": 0, "outcomes": {}, "aggregate_execution_s": None,
                     "wall_time_s": None, "peak_concurrency": None,
                     "effective_parallelism": None, "queue_wait": None,
                     "startup_overhead": None, "task_duration": None,
                     "time_to_first_delegation_s": None, "turn_to_first_delegation_s": None,
                     "coordinator_vs_delegated": {}, "orchestration_warnings": [],
                     "workers": []},
        "debug": {"summary": {}, "requests": [], "events": []},
    }


# ---------------------------------------------------------------------------
# Registration / discovery
# ---------------------------------------------------------------------------

class TestCommandRegistration:
    def test_stats_registered_with_views_and_busy_dispatch(self):
        cmd = resolve_command("stats")
        assert cmd is not None
        assert cmd.name == "stats"
        assert cmd.category == "Info"
        assert cmd.busy_policy == "dispatch"
        assert cmd.subcommands == STATS_SUBCOMMANDS == (
            "last", "tokens", "tools", "models", "children", "debug", "json")
        assert "last" in cmd.args_hint and "json" in cmd.args_hint
        assert "performance" in cmd.description and "delegation" in cmd.description

    def test_tokens_registered_as_alias_surface(self):
        cmd = resolve_command("tokens")
        assert cmd is not None
        assert cmd.name == "tokens"
        assert cmd.category == "Info"
        assert cmd.busy_policy == "dispatch"
        assert "/stats tokens" in cmd.description

    def test_descriptions_are_telegram_safe(self):
        """BotFather rejects Unicode dashes; keep the registry entry plain ASCII (issue #2925)."""
        for name in ("stats", "tokens"):
            cmd = resolve_command(name)
            assert not any(char in cmd.description for char in UNICODE_DASHES), cmd.description
            assert cmd.description.isascii(), cmd.description
            assert "-" not in cmd.name

    def test_help_and_autocomplete_discovery(self):
        commands = build_commands()
        assert "/stats" in commands and "/tokens" in commands
        assert "last" in commands["/stats"]
        assert SUBCOMMANDS["/stats"] == list(STATS_SUBCOMMANDS)
        assert "/tokens" not in SUBCOMMANDS  # no subcommands of its own

        from prompt_toolkit.completion import CompleteEvent
        from prompt_toolkit.document import Document

        completer = SlashCommandCompleter()
        tops = {c.text for c in completer.get_completions(
            Document(text="/sta"), CompleteEvent(completion_requested=True))}
        assert "stats" in tops
        views = {c.text for c in completer.get_completions(
            Document(text="/stats "), CompleteEvent(completion_requested=True))}
        assert set(STATS_SUBCOMMANDS) == views
        alias = {c.text for c in completer.get_completions(
            Document(text="/toke"), CompleteEvent(completion_requested=True))}
        assert "tokens" in alias

    def test_gateway_help_lists_both(self):
        joined = "\n".join(gateway_help_lines())
        assert "`/stats" in joined
        assert "`/tokens" in joined

    def test_desktop_registry_offers_both(self):
        from hermes_cli.commands import desktop_surface_registry

        registry = desktop_surface_registry()
        assert registry["/stats"] is None
        assert registry["/tokens"] is None
        committed = json.loads(
            (__import__("pathlib").Path(__file__).resolve().parents[2]
             / "apps" / "desktop" / "src" / "lib" / "desktop-slash-registry.json").read_text(
                 encoding="utf-8"))
        assert committed["/stats"] is None and committed["/tokens"] is None

    def test_registry_names_stay_unique(self):
        names = [cmd.name for cmd in COMMAND_REGISTRY]
        assert names.count("stats") == 1 and names.count("tokens") == 1


# ---------------------------------------------------------------------------
# Rendering: all eight outputs, two widths
# ---------------------------------------------------------------------------

ALL_VIEWS = ("", "last", "tokens", "tools", "models", "children", "debug")


def _assert_plain_and_fits(text: str, width: int):
    assert text and not text.startswith(" ") and not text.endswith("\n")
    assert not RICH_TAG.search(text), f"Rich markup leaked into /stats output: {text!r}"
    overlong = [line for line in text.splitlines() if len(line) > width]
    assert not overlong, f"lines exceed {width} columns: {overlong!r}"


@pytest.mark.parametrize("view", ALL_VIEWS)
@pytest.mark.parametrize("width", (56, 120))
def test_every_view_renders_plainly_at_both_widths(view, width):
    text = render_stats(sample_payload(), view, width=width)
    _assert_plain_and_fits(text, width)


class TestSummaryView:
    def test_dense_session_summary(self):
        text = render_stats(sample_payload(), "", width=120)
        for expected in ("Session stats", "sess_abc123def456", "claude-sonnet-4.5", "running",
                         "age 5m 12.4s", "active 5m 01.2s", "idle 11.2s",
                         "turns 4 (3 ok, 1 failed)", "api 9", "p50 8.40s", "ttfc", "ttft",
                         "42.3 tok/s", "direct 38.2k", "aux 2.1k", "delegated 12k",
                         "inclusive 52.3k", "cache hit 49.9%", "51k / 200k", "25.5%",
                         "$0.1532 (mixed)", "21 calls", "x1.39", "3  wall", "x2.25"):
            assert expected in text, expected
        assert STATS_SCHEMA_VERSION in text

    def test_legacy_session_is_labelled(self):
        payload = sample_payload()
        payload["session"].update(legacy_historical=True, agent_running=False,
                                  active_wall_s=None, user_idle_s=None)
        text = render_stats(payload, "", width=100)
        assert "historical" in text
        assert "idle" in text  # state word, not the idle metric
        assert "active n/a" not in text  # unmeasured fragments are omitted, never zeroed

    def test_children_delegation_line_only_when_children_exist(self):
        payload = sample_payload()
        assert "first delegation 4.20s" in render_stats(payload, "", width=120)
        payload["children"] = {"total_children": 0, "outcomes": {}}
        assert "first delegation" not in render_stats(payload, "", width=120)


class TestLastTurnView:
    def test_last_turn_phases_and_tokens(self):
        text = render_stats(sample_payload(), "last", width=120)
        assert "Last turn" in text and "turn_9" in text and "completed" in text
        assert "exit: stop" in text
        for phase in ("llm", "tools", "compression", "delegation", "backoff", "overhead"):
            assert phase in text, phase
        assert "tool aggregate 7.00s" in text and "concurrency x1.40" in text
        assert "in 12,340" in text and "out 2,100" in text and "64.8%" in text
        assert "Phases" in text and "37.5%" in text

    def test_running_and_failed_turns_render(self):
        payload = sample_payload()
        payload["last_turn"].update(status="running", ended_at_utc=None, error=None)
        assert "running" in render_stats(payload, "last", width=100)
        payload["last_turn"].update(status="failed", error="tool crashed: boom")
        text = render_stats(payload, "last", width=100)
        assert "failed" in text and "tool crashed: boom" in text

    def test_no_turns_is_explicit(self):
        assert "No turns recorded" in render_stats(empty_payload(), "last", width=80)

    def test_error_strings_are_scrubbed(self):
        payload = sample_payload()
        payload["last_turn"]["error"] = "auth failed: api_key=sk-deadbeef0123456789"
        text = render_stats(payload, "last", width=120)
        assert "sk-deadbeef0123456789" not in text
        assert "api_key=***" in text


class TestTokensView:
    def test_four_buckets_and_aux_tasks(self):
        text = render_stats(sample_payload(), "tokens", width=120)
        for label in ("Direct", "Auxiliary", "Delegated", "Inclusive"):
            assert label in text
        assert "compaction" in text and "title" in text
        assert "context 51,000 / 200,000 tokens" in text and "remaining 149,000" in text
        assert "reclaimed 12,000 tokens" in text
        assert "$0.1201 (actual)" in text and "$0.0021 (est.)" in text
        assert "$0.1532 (mixed)" in text
        assert "provenance 2026-11-01" in text

    def test_unavailable_buckets_render_na_not_zero(self):
        text = render_stats(empty_payload(), "tokens", width=120)
        assert "n/a" in text
        assert "$0.00" not in text
        assert "0.0s" not in text

    def test_occupancy_tolerates_fraction_or_percent(self):
        payload = sample_payload()
        payload["tokens"]["context"].update(used_tokens=None, context_length=None,
                                            occupancy_pct=0.25, remaining_tokens=None)
        assert "25.0% used" in render_stats(payload, "tokens", width=120)

    def test_narrow_stacks_buckets(self):
        text = render_stats(sample_payload(), "tokens", width=56)
        assert "Direct  calls=6" in text
        assert "total=" in text


class TestToolsView:
    def test_tool_table_sorted_by_aggregate(self):
        text = render_stats(sample_payload(), "tools", width=120)
        assert "calls 21" in text and "1 failure" not in text and "failures 1" in text
        assert "wall 8.90s" in text and "aggregate 12.4s" in text and "x1.39" in text
        assert "peak 3" in text and "p50 120ms" in text and "p95 1.20s" in text
        terminal = text.index("terminal")
        read_file = text.index("read_file")
        assert terminal < read_file  # 6.9s aggregate outranks 4.2s

    def test_no_tools_is_explicit(self):
        assert "no tool calls recorded" in render_stats(empty_payload(), "tools", width=80)


class TestModelsView:
    def test_grouped_by_model_provider_and_billing(self):
        text = render_stats(sample_payload(), "models", width=120)
        assert "claude-sonnet-4.5" in text and "anthropic" in text and "billing actual" in text
        assert "gpt-5-mini" in text and "billing estimated" in text
        assert "compaction" in text
        assert "$0.1201 (actual)" in text and "$0.0021 (est.)" in text

    def test_no_models_is_explicit(self):
        assert "no per-model usage" in render_stats(empty_payload(), "models", width=80)


class TestChildrenView:
    def test_coordinator_vs_delegated_and_workers(self):
        text = render_stats(sample_payload(), "children", width=120)
        assert "children 3" in text and "completed 2" in text and "failed 1" in text
        assert "aggregate 45.0s" in text and "wall 20.0s" in text and "x2.25" in text
        assert "queue wait p50 120ms" in text and "startup p50 900ms" in text
        assert "coordinator api 9" in text and "delegated api 6" in text and "22.9%" in text
        assert "worker 2 waited 0.6s" in text
        assert "researcher" in text and "writer" in text and "failed" in text

    def test_time_to_first_delegation_rendered(self):
        text = render_stats(sample_payload(), "children", width=120)
        assert "time to first delegation 4.20s" in text
        assert "turn-relative 1.80s" in text

    def test_time_to_first_delegation_accepts_distribution(self):
        payload = sample_payload()
        payload["children"]["time_to_first_delegation_s"] = {"p50": 2.5, "p95": 3.0}
        text = render_stats(payload, "children", width=120)
        assert "time to first delegation 2.50s" in text

    def test_missing_delegation_metric_says_unavailable(self):
        payload = sample_payload()
        payload["children"]["time_to_first_delegation_s"] = None
        payload["children"].pop("turn_to_first_delegation_s")
        payload["timings"].pop("time_to_first_delegation_s", None)
        text = render_stats(payload, "children", width=120)
        assert "time to first delegation unavailable" in text
        assert "turn-relative" not in text

    def test_no_children_is_explicit(self):
        assert "no delegated children" in render_stats(empty_payload(), "children", width=80)


class TestDebugView:
    def test_requests_events_and_redaction(self):
        text = render_stats(sample_payload(), "debug", width=120)
        assert "requests 12" in text and "retries 1" in text and "stalls 2" in text
        assert "Recent requests" in text and "Events" in text
        assert "429" in text
        assert "sk-abcdef0123456789" not in text
        assert "api_key=***" in text
        assert "backing off 1.5s" in text

    def test_no_telemetry_is_explicit(self):
        assert "no request telemetry" in render_stats(empty_payload(), "debug", width=80)


class TestJsonView:
    def test_pure_json_round_trip(self):
        payload = sample_payload()
        text = render_stats(payload, "json")
        assert text.startswith("{")
        assert not text.startswith(" ")
        parsed = json.loads(text)
        assert parsed == payload
        assert parsed["schema_version"] == "hermes.cli_stats.v1"

    def test_json_keeps_missing_measurements_null(self):
        parsed = json.loads(render_stats(empty_payload(), "json"))
        assert parsed["last_turn"] is None
        assert parsed["tokens"]["direct"]["total_tokens"] is None
        assert parsed["session"]["session_age_s"] is None

    def test_json_validates_against_contract_schema(self):
        jsonschema = pytest.importorskip("jsonschema")
        schema = {
            "type": "object",
            "required": ["schema_version", "generated_at_utc", "session", "timings",
                         "tokens", "tools", "models", "children", "debug"],
            "properties": {
                "schema_version": {"const": "hermes.cli_stats.v1"},
                "generated_at_utc": {"type": "string"},
                "session": {
                    "type": "object",
                    "required": ["session_id", "turn_count", "agent_running"],
                    "properties": {
                        "session_id": {"type": ["string", "null"]},
                        "turn_count": {"type": ["integer", "null"]},
                        "agent_running": {"type": "boolean"},
                        "session_age_s": {"type": ["number", "null"]},
                    },
                },
                "last_turn": {"type": ["object", "null"]},
                "tokens": {
                    "type": "object",
                    "required": ["direct", "auxiliary", "delegated", "inclusive"],
                    "properties": {
                        "direct": {"$ref": "#/definitions/bucket"},
                        "auxiliary": {"$ref": "#/definitions/bucket"},
                        "delegated": {"$ref": "#/definitions/bucket"},
                        "inclusive": {"$ref": "#/definitions/bucket"},
                    },
                },
                "tools": {"type": "object"},
                "models": {"type": "object"},
                "children": {"type": "object"},
                "debug": {"type": "object"},
            },
            "definitions": {
                "bucket": {
                    "type": "object",
                    "required": ["available", "api_calls", "total_tokens", "cache_hit_rate"],
                    "properties": {
                        "available": {"type": "boolean"},
                        "api_calls": {"type": "integer"},
                        "total_tokens": {"type": ["integer", "null"]},
                        "cache_hit_rate": {"type": ["number", "null"]},
                    },
                },
            },
        }
        for payload in (sample_payload(), empty_payload()):
            jsonschema.validate(json.loads(render_stats(payload, "json")), schema)


class TestUsageAndUnknownViews:
    def test_unknown_view_lists_valid_views(self):
        text = render_stats(sample_payload(), "bogus", width=80)
        assert "Unknown stats view 'bogus'" in text
        assert "/stats [last|tokens|tools|models|children|debug|json]" in text

    def test_bare_stats_prefix_tolerated(self):
        assert render_stats(sample_payload(), "/stats tokens", width=100).startswith(
            "Token accounting")


class TestAdaptiveLayout:
    def test_narrow_is_stacked_and_wide_is_aligned(self):
        narrow = render_stats(sample_payload(), "tools", width=56)
        wide = render_stats(sample_payload(), "tools", width=120)
        assert "calls=9" in narrow and "calls=9" not in wide
        assert "  terminal" in wide
        assert len(wide.splitlines()) < len(narrow.splitlines())

    def test_wide_drops_optional_columns_instead_of_overflowing(self):
        text = render_stats(sample_payload(), "models", width=96)
        _assert_plain_and_fits(text, 96)
        assert "claude-sonnet-4.5" in text

    def test_width_clamped_to_readable_range(self):
        text = render_stats(sample_payload(), "", width=5)
        _assert_plain_and_fits(text, 40)

    def test_default_width_without_tty(self, monkeypatch):
        monkeypatch.delenv("COLUMNS", raising=False)
        text = render_stats(sample_payload(), "tools")
        assert "calls 21" in text


# ---------------------------------------------------------------------------
# Missing data: never fabricated zeroes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("view", ALL_VIEWS)
def test_missing_measurements_never_render_as_zero(view):
    text = render_stats(empty_payload(), view, width=120)
    assert "$0.00" not in text
    assert "0.0s" not in text
    assert "0ms" not in text
    # Every unmeasured numeric area says n/a (or is omitted from prose lines).
    if view in {"tokens", "tools", "debug"}:
        assert "n/a" in text


def test_missing_wall_time_is_na_not_zero():
    payload = sample_payload()
    payload["tools"].update(wall_time_s=None, aggregate_time_s=None, concurrency_factor=None)
    text = render_stats(payload, "tools", width=120)
    assert "wall n/a" in text and "aggregate n/a" in text
    assert "0.0s" not in text


def test_missing_cost_is_na_with_unknown_provenance():
    payload = sample_payload()
    payload["tokens"]["cost"] = {"inclusive": {"display_usd": None, "status": "unknown"}}
    text = render_stats(payload, "tokens", width=120)
    assert "$0.00" not in text
    assert "n/a" in text


# ---------------------------------------------------------------------------
# CLI handler: dispatch, alias parity, invalid args, zero side effects
# ---------------------------------------------------------------------------

CLI_PY = pathlib.Path(__file__).resolve().parents[2] / "cli.py"


def _load_slash_dispatch() -> dict[str, tuple[str, bool]]:
    """Read ``HermesCLI._SLASH_DISPATCH`` straight out of cli.py without importing it.

    Importing the real facade runs ``hermes_bootstrap``, which stats the checkout's git
    metadata -- under the guard-protected real Hermes home for a test worktree -- so the
    wiring is verified from the source it is written in.
    """
    tree = ast.parse(CLI_PY.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "HermesCLI":
            for statement in node.body:
                target = getattr(statement, "target", None)
                value = getattr(statement, "value", None)
                if isinstance(target, ast.Name) and target.id == "_SLASH_DISPATCH" \
                        and isinstance(value, ast.Dict):
                    table = {}
                    for key, entry in zip(value.keys, value.values):
                        if isinstance(key, ast.Constant) and isinstance(entry, ast.Tuple):
                            method, pass_arg = entry.elts
                            table[key.value] = (method.value, pass_arg.value)
                    return table
    raise AssertionError("HermesCLI._SLASH_DISPATCH not found in cli.py")


def _install_cli_stub(monkeypatch):
    """Minimal ``cli`` module for the mixin's two lazy imports.

    ``_busy_inline_command`` imports ``_looks_like_slash_command`` and the stats printer
    imports ``_cprint``/``_pt_app_is_running``; those are the only facade names this surface
    touches, so a stub exercises the real mixin code without booting the whole CLI.
    """
    module = types.ModuleType("cli")

    def _looks_like_slash_command(text: str) -> bool:
        if not text or not text.startswith("/"):
            return False
        return "/" not in text.split()[0][1:]

    module._looks_like_slash_command = _looks_like_slash_command
    module._pt_app_is_running = lambda: False
    module._cprint = lambda text, **_kwargs: print(text)
    monkeypatch.setitem(sys.modules, "cli", module)
    return module


@pytest.fixture(autouse=True)
def _cli_facade_stub(monkeypatch):
    _install_cli_stub(monkeypatch)


def _make_cli(*, running: bool = False):
    """A CLI host carrying the real mixin methods (no heavy ``cli`` import)."""
    from hermes_cli.cli_info_mixin import CLIInfoMixin

    class _StatsHost(CLIInfoMixin):
        pass

    host = _StatsHost()
    host.session_id = "sess_stub_0001"
    host.model = "claude-sonnet-4.5"
    host.provider = "anthropic"
    host.agent = types.SimpleNamespace(model="claude-sonnet-4.5")
    host._session_db = None
    host._agent_running = running
    host.conversation_history = [{"role": "user", "content": "hello"}]
    return host


def _install_fake_collector(monkeypatch, payload, calls=None):
    """Install a fake ``hermes_cli.stats_collector`` module the handlers will import."""
    module = types.ModuleType("hermes_cli.stats_collector")

    def collect_session_stats(session_id, **kwargs):
        if calls is not None:
            calls.append({"session_id": session_id, **kwargs})
        return copy.deepcopy(payload)

    module.collect_session_stats = collect_session_stats
    monkeypatch.setitem(sys.modules, "hermes_cli.stats_collector", module)
    return module


class TestCliDispatch:
    def test_slash_dispatch_table_wires_both_handlers(self):
        dispatch = _load_slash_dispatch()
        assert dispatch["stats"] == ("_handle_stats_command", True)
        assert dispatch["tokens"] == ("_handle_tokens_command", True)

    def test_handlers_exist_on_the_info_mixin(self):
        from hermes_cli.cli_info_mixin import CLIInfoMixin

        for name in ("_handle_stats_command", "_handle_tokens_command",
                     "_should_handle_stats_command_inline", "_collect_stats_payload"):
            assert callable(getattr(CLIInfoMixin, name)), name

    def test_stats_prints_summary(self, monkeypatch, capsys):
        _install_fake_collector(monkeypatch, sample_payload())
        cli = _make_cli()
        cli._handle_stats_command("/stats")
        out = capsys.readouterr().out
        assert "Session stats" in out and "claude-sonnet-4.5" in out

    def test_tokens_is_alias_for_stats_tokens(self, monkeypatch, capsys):
        _install_fake_collector(monkeypatch, sample_payload())
        cli = _make_cli()
        cli._handle_stats_command("/stats tokens")
        via_stats = capsys.readouterr().out
        cli._handle_tokens_command("/tokens")
        via_alias = capsys.readouterr().out
        assert via_stats == via_alias
        assert "Token accounting" in via_alias

    def test_tokens_json_matches_stats_json(self, monkeypatch, capsys):
        _install_fake_collector(monkeypatch, sample_payload())
        cli = _make_cli()
        cli._handle_tokens_command("/tokens json")
        alias_json = capsys.readouterr().out
        cli._handle_stats_command("/stats --json")
        stats_json = capsys.readouterr().out
        assert json.loads(alias_json) == json.loads(stats_json)
        assert json.loads(alias_json)["schema_version"] == "hermes.cli_stats.v1"

    def test_every_view_reachable_through_the_handler(self, monkeypatch, capsys):
        _install_fake_collector(monkeypatch, sample_payload())
        cli = _make_cli()
        for view in STATS_SUBCOMMANDS:
            cli._handle_stats_command(f"/stats {view}")
            out = capsys.readouterr().out
            assert out.strip(), view
            if view == "json":
                json.loads(out)
            else:
                assert not RICH_TAG.search(out)

    def test_invalid_arguments_print_usage(self, monkeypatch, capsys):
        _install_fake_collector(monkeypatch, sample_payload())
        cli = _make_cli()
        cli._handle_stats_command("/stats bogus")
        out = capsys.readouterr().out
        assert "Unknown /stats arguments: bogus" in out
        assert "/stats [last|tokens|tools|models|children|debug|json]" in out

        cli._handle_tokens_command("/tokens last")
        out = capsys.readouterr().out
        assert "Unknown /tokens arguments: last" in out
        assert "/tokens [json]" in out

    def test_help_prints_usage_without_collecting(self, monkeypatch, capsys):
        calls: list = []
        _install_fake_collector(monkeypatch, sample_payload(), calls)
        cli = _make_cli()
        cli._handle_stats_command("/stats help")
        assert "/stats [last|" in capsys.readouterr().out
        assert calls == []

    def test_debug_output_is_force_redacted(self, monkeypatch, capsys):
        _install_fake_collector(monkeypatch, sample_payload())
        cli = _make_cli()
        cli._handle_stats_command("/stats debug")
        out = capsys.readouterr().out
        assert "sk-abcdef0123456789" not in out
        assert "429" in out


class TestStatsViewParsing:
    @pytest.mark.parametrize("args,default,expected", [
        ([], "", ""),
        ([], "tokens", "tokens"),
        (["last"], "", "last"),
        (["JSON"], "", "json"),
        (["--json"], "", "json"),
        (["--last"], "", "last"),
        (["tokens", "--json"], "", "json"),
        (["tokens", "json"], "", "json"),
        (["help"], "", "help"),
        (["-h"], "", "help"),
        (["--help"], "", "help"),
        (["bogus"], "", None),
        (["last", "extra"], "", None),
        (["help", "json"], "", None),
    ])
    def test_view_resolution(self, args, default, expected):
        from hermes_cli.cli_info_mixin import _stats_view

        assert _stats_view(args, default) == expected

    def test_tokens_alias_view_scope(self):
        from hermes_cli.cli_info_mixin import _stats_view

        allowed = ("tokens",)
        assert _stats_view([], "tokens", allowed=allowed) == "tokens"
        assert _stats_view(["tokens"], "tokens", allowed=allowed) == "tokens"
        assert _stats_view(["json"], "tokens", allowed=allowed) == "json"
        assert _stats_view(["help"], "tokens", allowed=allowed) == "help"
        assert _stats_view(["last"], "tokens", allowed=allowed) is None
        assert _stats_view(["debug", "json"], "tokens", allowed=allowed) is None


class TestBusyInlineDispatch:
    def test_detects_stats_and_tokens_while_running(self):
        cli = _make_cli(running=True)
        assert cli._should_handle_stats_command_inline("/stats") is True
        assert cli._should_handle_stats_command_inline("/stats last") is True
        assert cli._should_handle_stats_command_inline("/tokens") is True
        assert cli._should_handle_stats_command_inline("/tokens json") is True

    def test_idle_input_is_not_inline(self):
        cli = _make_cli(running=False)
        assert cli._should_handle_stats_command_inline("/stats") is False

    def test_other_commands_and_non_slash_are_not_inline(self):
        cli = _make_cli(running=True)
        for text in ("/status", "/context", "/statsfoo", "stats", ""):
            assert cli._should_handle_stats_command_inline(text) is False, text

    def test_images_take_the_normal_path(self):
        cli = _make_cli(running=True)
        assert cli._should_handle_stats_command_inline("/stats", has_images=True) is False

    def test_case_insensitive(self):
        cli = _make_cli(running=True)
        assert cli._should_handle_stats_command_inline("/STATS TOKENS") is True

    def test_tui_inline_chain_includes_stats(self):
        from hermes_cli.cli_tui_mixin import CLITuiMixin

        source = inspect.getsource(CLITuiMixin._tui_enter_inline_command)
        assert "_should_handle_stats_command_inline" in source
        assert "_should_handle_background_command_inline" in source


class TestReadOnlyGuarantees:
    def test_handler_makes_no_history_compression_or_agent_calls(self, monkeypatch, capsys):
        calls: list = []
        _install_fake_collector(monkeypatch, sample_payload(), calls)
        cli = _make_cli()
        history = copy.deepcopy(cli.conversation_history)

        def _explode(*_a, **_k):
            raise AssertionError("stats must not call the agent or compress")

        cli.agent.chat = _explode
        cli.agent.run = _explode
        cli._manual_compress = _explode
        cli.update_last_activity = _explode

        for command in ("/stats", "/stats last", "/stats tokens", "/stats tools",
                        "/stats models", "/stats children", "/stats debug",
                        "/stats json", "/tokens", "/tokens json"):
            if command.startswith("/tokens"):
                cli._handle_tokens_command(command)
            else:
                cli._handle_stats_command(command)

        capsys.readouterr()
        assert cli.conversation_history == history
        assert len(calls) == 10  # one read-only collection per rendered view
        for call in calls:
            assert call["session_id"] == "sess_stub_0001"
            assert call["agent"] is cli.agent
            assert call["cli"] is cli

    def test_no_session_db_writes(self, monkeypatch, capsys):
        class RecordingDB:
            def __init__(self):
                self.touched = []

            def __getattr__(self, name):
                def _record(*_a, **_k):
                    self.touched.append(name)
                return _record

        _install_fake_collector(monkeypatch, sample_payload())
        cli = _make_cli()
        db = RecordingDB()
        cli._session_db = db
        cli._handle_stats_command("/stats")
        cli._handle_tokens_command("/tokens")
        capsys.readouterr()
        assert db.touched == []

    def test_collector_failure_falls_back_without_raising(self, monkeypatch, capsys):
        module = types.ModuleType("hermes_cli.stats_collector")

        def boom(*_a, **_k):
            raise RuntimeError("db locked")

        module.collect_session_stats = boom
        monkeypatch.setitem(sys.modules, "hermes_cli.stats_collector", module)
        cli = _make_cli()
        cli._handle_stats_command("/stats")
        out = capsys.readouterr().out
        assert "live stats collector failed" in out or "collector" in out.lower()
        assert "Session stats" in out

    def test_fallback_payload_without_collector_module(self, monkeypatch):
        # ``None`` blocks Python from re-importing the on-disk module; deleting the entry
        # merely forces a fresh import and never exercises the fallback path.
        monkeypatch.setitem(sys.modules, "hermes_cli.stats_collector", None)
        cli = _make_cli()
        payload = cli._collect_stats_payload()
        assert payload["schema_version"] == "hermes.cli_stats.v1"
        assert payload["session"]["session_id"] == "sess_stub_0001"
        # No live telemetry -> unmeasured, never fabricated zeroes.
        assert payload["session"]["turn_count"] is None
        assert payload["tokens"]["inclusive"]["available"] is False
        # ... and it still renders.
        text = render_stats(payload, "", width=100)
        assert "Session stats" in text and "no usage recorded" in text


class TestStatusUntouched:
    def test_status_and_exit_summary_still_routed(self):
        dispatch = _load_slash_dispatch()
        assert dispatch["status"] == ("_show_session_status", False)
        from hermes_cli.cli_session_mixin import CLISessionMixin

        assert callable(CLISessionMixin._show_session_status)
        assert callable(CLISessionMixin._print_exit_summary)

    def test_no_exit_summary_edits(self):
        """Package 3 must not touch the exit summary: no stats call inside it."""
        from hermes_cli.cli_session_mixin import CLISessionMixin

        source = inspect.getsource(CLISessionMixin._print_exit_summary)
        assert "stats" not in source.lower()
