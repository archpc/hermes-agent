"""Regression fixtures for outbound tool-schema budgets, safety contracts, and usage accounting (WS1/WS3/WS5).

Established before implementation.
"""

from __future__ import annotations

import json


def _compact_len(obj) -> int:
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))


def test_native_tool_schemas_stay_within_compacted_budget_and_preserve_contracts():
    from tools.registry import discover_builtin_tools, registry

    discover_builtin_tools()
    native_cli = [
        "terminal", "read_file", "write_file", "patch", "search_files",
        "web_search", "web_extract", "browser_exec", "vision_analyze",
        "execute_code", "delegate_task", "clarify", "memory",
        "skills_list", "skill_view", "skill_manage",
    ]
    defs = {}
    for name in native_cli:
        entry = registry._tools.get(name)
        assert entry is not None, f"Expected native tool {name} to be registered"
        defs[name] = {"type": "function", "function": entry.schema}

    total_chars = sum(_compact_len(d) for d in defs.values())
    assert total_chars <= 22500, f"Native tool schemas total {total_chars} chars exceeds 22500 budget"

    # Preserve critical behavioral & safety contracts in descriptions
    dt_desc = defs["delegate_task"]["function"]["description"].lower()
    assert "self-report" in dt_desc or "verify" in dt_desc
    assert "poll" in dt_desc

    be_desc = defs["browser_exec"]["function"]["description"].lower()
    assert "vault" in be_desc or "browser_vault" in be_desc
    assert "password" in be_desc or "credential" in be_desc

    wf_desc = defs["write_file"]["function"]["description"].lower()
    assert "read_file" in wf_desc

    # Parameter sets must remain intact
    for name, expected_params in [
        ("delegate_task", {"action", "message", "subagent_id", "tasks"}),
        ("terminal", {"command", "timeout", "workdir", "background", "pty", "notify", "heartbeat", "persist_on_release"}),
        ("memory", {"target", "operations"}),
        ("skill_manage", {"operations"}),
        ("browser_exec", {"code", "session", "timeout_s"}),
        ("execute_code", {"code", "reset"}),
    ]:
        props = set(defs[name]["function"]["parameters"]["properties"].keys())
        assert expected_params.issubset(props), f"{name} missing params: {expected_params - props}"


def test_usage_bucket_total_tokens_does_not_double_count_reasoning_tokens():
    """reasoning_tokens is a subset of output_tokens across providers and must not be added again."""
    import pytest
    import persistence.conversation.usage as usage_mod

    UsageBucket = getattr(usage_mod, "UsageBucket", None)
    if UsageBucket is None:
        pytest.skip("UsageBucket removed in v0.23.6 (replaced by UsageTotals)")
    TokenCounts = usage_mod.TokenCounts

    bucket = UsageBucket(
        tokens=TokenCounts(
            input_tokens=18443,
            output_tokens=24,
            cache_read_tokens=0,
            cache_write_tokens=0,
            reasoning_tokens=19,
        ),
        api_call_count=1,
        known_cost_usd=0.0278,
        has_known_cost=True,
    )
    assert bucket.total_tokens == 18443 + 24
