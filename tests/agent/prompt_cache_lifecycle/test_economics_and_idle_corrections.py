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
        witness="w",
        snapshot=None,
        billing={"provider": "nous", "model": "anthropic/claude-opus-4-6"},
        api_mode="anthropic_messages",
        deadline_at=1000.0,
        ttl_s=300.0,
        budget=budget,
        last_billed_usd=0.25,
    )
    warmer._uncharge_miss(run)
    # Real expenditure must NOT be subtracted back out of budget.spent_usd
    assert budget.spent_usd >= 0.50
