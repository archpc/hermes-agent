"""Regression fixtures for cache warming economic corrections (WS4).

Established to verify:
1. Real miss/rewrite expenditure is never erased from budget.spent_usd / tool_spent_usd.
2. evaluate_economics rejects warming when cache_read >= input or when miss/rewrite risk exceeds expected gain.
3. Post-end_turn() idle warming is suppressed by default while in-turn tool-wait warming still works when economic.
"""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace

import pytest

import agent.prompt_cache_lifecycle as pcl


def test_evaluate_economics_rejects_non_discounted_cache_read():
    from agent.prompt_cache_lifecycle.economics import evaluate_economics

    pricing = SimpleNamespace(
        input_cost_per_million=Decimal("2.00"),
        output_cost_per_million=Decimal("10.00"),
        cache_read_cost_per_million=Decimal("2.00"),  # no read discount
        cache_write_cost_per_million=Decimal("2.50"),
        request_cost=None,
    )
    dec = evaluate_economics(pricing, cached_tokens=50_000, uncached_tokens=0)
    assert dec.action == "stop"


@pytest.mark.parametrize(
    "read, write",
    [
        ("2.00", "5.00"),   # read == inp even with 2.5x write penalty
        ("2.50", "5.00"),   # read > inp
        ("2.00", "0"),      # OpenAI-spec (write <= 0) with read >= inp
    ],
)
def test_evaluate_economics_rejects_all_non_discounted_read_shapes(read, write):
    from agent.prompt_cache_lifecycle.economics import evaluate_economics

    pricing = SimpleNamespace(
        input_cost_per_million=Decimal("2.00"),
        output_cost_per_million=Decimal("10.00"),
        cache_read_cost_per_million=Decimal(read),
        cache_write_cost_per_million=Decimal(write),
        request_cost=None,
    )
    dec = evaluate_economics(pricing, cached_tokens=100_000, uncached_tokens=0)
    assert dec.action == "stop"


def test_evaluate_economics_accounts_for_miss_rewrite_risk_on_large_prefix():
    """When cache_write > input (explicit marker route), a single miss pays the full write rate;
    economics must not claim unlimited savings ignoring spent_usd or high miss/rewrite risk."""
    from agent.prompt_cache_lifecycle.economics import evaluate_economics

    pricing = SimpleNamespace(
        input_cost_per_million=Decimal("5.00"),
        output_cost_per_million=Decimal("25.00"),
        cache_read_cost_per_million=Decimal("0.50"),
        cache_write_cost_per_million=Decimal("6.25"),
        request_cost=None,
    )
    # If already spent close to or above miss_cost, must stop
    dec_first = evaluate_economics(pricing, cached_tokens=100_000, uncached_tokens=0, spent_usd=0.0)
    dec_exhausted = evaluate_economics(
        pricing, cached_tokens=100_000, uncached_tokens=0, spent_usd=dec_first.miss_cost
    )
    assert dec_exhausted.action == "stop"
    assert dec_exhausted.within_miss is False

    # If observed_warm_usd meets or exceeds miss_cost, warming is net-negative and must stop
    dec_observed_negative = evaluate_economics(
        pricing, cached_tokens=100_000, uncached_tokens=0, observed_warm_usd=dec_first.miss_cost
    )
    assert dec_observed_negative.action == "stop"
    assert dec_observed_negative.expected_savings <= 0.0


def test_miss_expenditure_is_not_erased_by_uncharge_miss():
    """Actual billed spend on a cache refresh miss must remain accounted in budget.spent_usd and tool_spent_usd."""
    from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer, _Budget, _Run

    agent = SimpleNamespace(
        _executing_tools=False,
        session_id="test-sess",
        model="anthropic/claude-opus-4-6",
        provider="nous",
    )
    warmer = PromptCacheWarmer(agent)
    budget = _Budget(turn=0, used=1, spent_usd=0.50, last_warm_usd=0.25)
    run = _Run(
        api_kwargs={},
        client=None,
        model="anthropic/claude-opus-4-6",
        cached_tokens=100_000,
        uncached_tokens=0,
        ttl_s=300.0,
        deadline_at=1000.0,
        is_current=lambda: True,
        witness="w",
        billing={"provider": "nous", "model": "anthropic/claude-opus-4-6"},
        api_mode="anthropic_messages",
        budget=budget,
        last_billed_usd=0.25,
    )
    warmer._uncharge_miss(run)
    # Real expenditure must NOT be subtracted back out of budget.spent_usd,
    # while last_warm_usd is reset so a transient miss's write bill does not poison observed_warm_usd.
    assert budget.spent_usd >= 0.50
    assert budget.last_warm_usd == 0.0

    # Same invariant for in-turn tool-wait spend
    tool_run = _Run(
        api_kwargs={},
        client=None,
        model="anthropic/claude-opus-4-6",
        cached_tokens=100_000,
        uncached_tokens=0,
        ttl_s=300.0,
        deadline_at=1000.0,
        is_current=lambda: True,
        witness="w",
        billing={"provider": "nous", "model": "anthropic/claude-opus-4-6"},
        api_mode="anthropic_messages",
        budget=budget,
        inflight_tool=True,
        tool_spent_usd=1.90,
        last_billed_usd=1.90,
    )
    warmer._uncharge_miss(tool_run)
    assert tool_run.tool_spent_usd >= 1.90


def test_post_end_turn_idle_warming_suppressed_by_default_while_tool_wait_still_warms(monkeypatch, tmp_path):
    """Post-end_turn() idle keep-alives are suppressed by default, while active in-turn tool-wait
    warming (_executing_tools=True) still fires when economic."""
    from agent.prompt_cache_clock import attempt_facts, record_cache_response
    from agent.usage_pricing import PricingEntry, normalize_usage

    class _InertTimer:
        def __init__(self, delay, fn, args=()):
            self.delay, self.fn, self.args, self.daemon, self.name = delay, fn, args, True, ""

        def start(self):
            pass

        def cancel(self):
            pass

    class _Usage:
        def __init__(self, inp, out, read, write):
            self.input_tokens, self.output_tokens = inp, out
            self.cache_read_input_tokens, self.cache_creation_input_tokens = read, write

    class _Client:
        def __init__(self):
            self.calls = []
            self.messages = SimpleNamespace(create=self._create)

        @staticmethod
        def effective_output_cap(*, max_tokens=None, **_):
            return max_tokens

        def with_options(self, **kw):
            return self

        def _create(self, **kw):
            self.calls.append(kw)
            return SimpleNamespace(usage=_Usage(3, 1, 119_997, 0), content=[], stop_reason="max_tokens")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for key in ("HERMES_SESSION_SOURCE", "HERMES_SESSION_SOURCE_EXPLICIT", "HERMES_SINGLE_QUERY_SESSION"):
        monkeypatch.delenv(key, raising=False)
    pricing = PricingEntry(
        input_cost_per_million=Decimal(5),
        output_cost_per_million=Decimal(25),
        cache_read_cost_per_million=Decimal("0.5"),
        cache_write_cost_per_million=Decimal(10),
        source="official_docs_snapshot",
    )
    monkeypatch.setattr("agent.usage_pricing.get_pricing_entry", lambda *a, **k: pricing)
    monkeypatch.setattr(pcl.PromptCacheWarmer, "_pricing", lambda self: pricing)
    monkeypatch.setattr(pcl.warmer.threading, "Timer", _InertTimer)

    client = _Client()
    agent = SimpleNamespace(
        api_mode="anthropic_messages",
        _use_prompt_caching=True,
        _cache_disabled=False,
        _cache_ttl="1h",
        _interrupt_requested=False,
        _anthropic_client=client,
        model="claude-opus-4-7",
        provider="anthropic",
        base_url="https://api.anthropic.com",
        api_key="",
        session_api_calls=7,
        session_prompt_tokens=0,
        session_completion_tokens=0,
        session_total_tokens=0,
        session_input_tokens=0,
        session_output_tokens=0,
        session_cache_read_tokens=0,
        session_cache_write_tokens=0,
        session_reasoning_tokens=0,
        session_estimated_cost_usd=0.0,
        _session_db=None,
        session_id="s-idle-off",
        log_prefix="",
        platform="cli",
        compression_enabled=True,
        _user_turn_count=1,
        _executing_tools=False,
        context_compressor=SimpleNamespace(
            compression_count=0,
            last_prompt_tokens=150_000,
            threshold_tokens=200_000,
            summary_target_ratio=0.2,
            last_compression_rough_tokens=0,
            awaiting_real_usage_after_compression=False,
            get_active_compression_failure_cooldown=lambda: None,
        ),
    )
    mark = {"type": "ephemeral", "ttl": "1h"}
    request = {
        "model": "claude-opus-4-7",
        "max_tokens": 8192,
        "stream": True,
        "system": [{"type": "text", "text": "sys", "cache_control": mark}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": mark}]}],
    }
    response = SimpleNamespace(usage=_Usage(50, 30, 0, 119_950))

    # 1. In-turn tool wait: warmer arms and fires while _executing_tools is True
    agent._prompt_cache_attempt = attempt_facts(request)
    record_cache_response(
        agent,
        normalize_usage(response.usage, provider=agent.provider, api_mode=agent.api_mode),
        model=agent.model,
        provider=agent.provider,
        base_url=agent.base_url,
        api_mode=agent.api_mode,
    )
    warmer = pcl.get_prompt_cache_warmer(agent)
    assert warmer.start(request, response) is None
    assert warmer._run is not None
    assert warmer._run.idle_ok is False
    agent._executing_tools = True
    warmer._refresh(warmer._run)
    assert len(client.calls) == 1, "in-turn tool wait must still warm when economic"

    # 2. Turn settles: end_turn() must cancel warming by default (no post-turn idle pings)
    agent._executing_tools = False
    pcl.end_turn_prompt_cache_warming(agent)
    assert warmer._run is None
    assert warmer.status["reason"] == "agent run settled"
    assert len(client.calls) == 1

    # 3. Explicit config opt-in (prompt_caching.idle_warming: true) enables post-end_turn idle warming
    (tmp_path / "config.yaml").write_text("prompt_caching:\n  idle_warming: true\n", encoding="utf-8")
    agent._user_turn_count = 2
    assert warmer.start(request, response) is None
    assert warmer._run is not None
    assert warmer._run.idle_ok is True
    pcl.end_turn_prompt_cache_warming(agent)
    assert warmer._run is not None

