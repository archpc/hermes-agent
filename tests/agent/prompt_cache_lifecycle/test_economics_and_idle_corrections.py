"""Regression fixtures for cache warming economic corrections (WS4).

Established before implementation to verify:
1. Real miss/rewrite expenditure is never erased from budget.spent_usd / tool_spent_usd.
2. evaluate_economics rejects warming when cache_read >= input or when miss/rewrite risk exceeds expected gain.
3. Post-end_turn() idle warming does not fire unjustified keep-alives while user is idle.
"""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace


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


def test_miss_expenditure_is_not_erased_by_uncharge_miss():
    """Actual billed spend on a cache refresh miss must remain accounted in budget.spent_usd."""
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
        is_current=lambda: True,
        witness=("w",),
        billing={"provider": "nous", "model": "anthropic/claude-opus-4-6"},
        api_mode="anthropic_messages",
        deadline_at=1000.0,
        ttl_s=300.0,
        budget=budget,
        last_billed_usd=0.25,
    )
    warmer._uncharge_miss(run)
    # Real expenditure must NOT be subtracted back out of budget.spent_usd, while last_warm_usd resets
    assert budget.spent_usd >= 0.50
    assert budget.last_warm_usd == 0.0


def test_idle_warming_enabled_defaults_true_and_respects_config_and_attr(monkeypatch):
    from agent.prompt_cache_lifecycle.warmer import _idle_warming_enabled
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["prompt_caching"]["idle_warming"] is True

    agent = SimpleNamespace()
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"prompt_caching": {}})
    assert _idle_warming_enabled(agent) is True

    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"prompt_caching": {"idle_warming": False}},
    )
    assert _idle_warming_enabled(agent) is False

    # Explicit agent attribute overrides config
    agent._idle_warming_enabled = True
    assert _idle_warming_enabled(agent) is True
    agent._idle_warming_enabled = False
    assert _idle_warming_enabled(agent) is False
