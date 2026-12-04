"""Global OpenRouter provider exclusions are a floor, not a default.

``provider_routing.ignore`` must hold for every OpenRouter request: the agent wire
(provider profile), the auxiliary client, a per-model ``provider_routing.models``
overlay, and an explicit caller-supplied ``provider`` object. These tests are
offline — no network, no credentials, no live config mutation.
"""

import copy

import pytest

from hermes_constants import (
    apply_provider_routing_exclusions,
    provider_routing_exclusions,
)

MODEL = "z-ai/glm-5.3-flash"
MESSAGES = [{"role": "user", "content": "ping"}]
GLOBAL = {"ignore": ["gmicloud"]}


# --- helper: parsing ---------------------------------------------------------


@pytest.mark.parametrize(
    "cfg,expected",
    [
        ({"provider_routing": {"ignore": ["gmicloud"]}}, ["gmicloud"]),
        ({"provider_routing": {"ignore": ["GMICloud", " gmicloud ", ""]}}, ["gmicloud"]),
        ({"provider_routing": {"ignore": "gmicloud"}}, []),
        ({"provider_routing": {"ignore": []}}, []),
        ({"provider_routing": {}}, []),
        ({"provider_routing": None}, []),
        ({}, []),
        (None, []),
    ],
)
def test_exclusions_parsing(cfg, expected):
    assert provider_routing_exclusions(cfg) == expected


# --- helper: floor semantics -------------------------------------------------


def test_floor_strips_only_and_unions_ignore():
    out = apply_provider_routing_exclusions({"only": ["gmicloud", "anthropic"]}, ["gmicloud"])
    assert out["only"] == ["anthropic"]
    assert out["ignore"] == ["gmicloud"]


def test_floor_strips_order_and_keeps_legitimate_entries():
    out = apply_provider_routing_exclusions({"order": ["anthropic", "gmicloud"]}, ["gmicloud"])
    assert out["order"] == ["anthropic"]
    assert out["ignore"] == ["gmicloud"]


def test_floor_drops_only_when_every_entry_is_excluded():
    out = apply_provider_routing_exclusions({"only": ["gmicloud"]}, ["gmicloud"])
    assert "only" not in out
    assert out["ignore"] == ["gmicloud"]


def test_floor_dedupes_and_preserves_existing_ignore():
    out = apply_provider_routing_exclusions({"ignore": ["wafer", "gmicloud"]}, ["gmicloud"])
    assert out["ignore"] == ["wafer", "gmicloud"]


def test_floor_does_not_mutate_input():
    prefs = {"only": ["gmicloud"], "ignore": ["wafer"]}
    snapshot = copy.deepcopy(prefs)
    apply_provider_routing_exclusions(prefs, ["gmicloud"])
    assert prefs == snapshot


def test_no_exclusions_is_a_passthrough():
    prefs = {"only": ["gmicloud"], "sort": "price"}
    assert apply_provider_routing_exclusions(prefs, []) == prefs


def test_floor_handles_none_prefs():
    assert apply_provider_routing_exclusions(None, ["gmicloud"]) == {"ignore": ["gmicloud"]}


# --- auxiliary path ----------------------------------------------------------


def _aux_kwargs(monkeypatch, routing, extra_body=None):
    from agent import auxiliary_client as ac
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"provider_routing": routing}, raising=True
    )
    return ac._build_call_kwargs("openrouter", MODEL, MESSAGES, extra_body=extra_body)


def test_aux_applies_global_ignore(monkeypatch):
    provider = _aux_kwargs(monkeypatch, GLOBAL)["extra_body"]["provider"]
    assert provider == {"ignore": ["gmicloud"]}


def test_aux_caller_cannot_select_excluded_provider(monkeypatch):
    provider = _aux_kwargs(monkeypatch, GLOBAL, {"provider": {"only": ["gmicloud"]}})["extra_body"]["provider"]
    assert "only" not in provider
    assert provider["ignore"] == ["gmicloud"]


def test_aux_caller_ignore_cannot_drop_global(monkeypatch):
    provider = _aux_kwargs(monkeypatch, GLOBAL, {"provider": {"ignore": ["wafer"]}})["extra_body"]["provider"]
    assert provider["ignore"] == ["wafer", "gmicloud"]


def test_aux_per_model_override_cannot_erase_global(monkeypatch):
    routing = {"ignore": ["gmicloud"], "models": {MODEL: {"ignore": []}}}
    provider = _aux_kwargs(monkeypatch, routing)["extra_body"]["provider"]
    assert provider["ignore"] == ["gmicloud"]


def test_aux_per_model_override_can_add(monkeypatch):
    routing = {"ignore": ["gmicloud"], "models": {MODEL: {"ignore": ["wafer"]}}}
    provider = _aux_kwargs(monkeypatch, routing)["extra_body"]["provider"]
    assert provider["ignore"] == ["wafer", "gmicloud"]


def test_aux_legitimate_caller_selection_survives(monkeypatch):
    provider = _aux_kwargs(monkeypatch, GLOBAL, {"provider": {"only": ["anthropic"], "sort": "price"}})["extra_body"]["provider"]
    assert provider["only"] == ["anthropic"]
    assert provider["sort"] == "price"
    assert provider["ignore"] == ["gmicloud"]


def test_aux_non_openrouter_untouched(monkeypatch):
    from agent import auxiliary_client as ac
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"provider_routing": GLOBAL}, raising=True)
    kwargs = ac._build_call_kwargs("nous", "openai/gpt-6-luna", MESSAGES)
    assert "provider" not in (kwargs.get("extra_body") or {})


# --- agent wire path ---------------------------------------------------------


def _agent_body(monkeypatch, routing, prefs):
    from providers import get_provider_profile
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"provider_routing": routing}, raising=True
    )
    profile = get_provider_profile("openrouter")
    return profile.build_extra_body(model=MODEL, provider_preferences=prefs, session_id="t")


def test_agent_wire_applies_global_ignore(monkeypatch):
    body = _agent_body(monkeypatch, GLOBAL, None)
    assert body["provider"] == {"ignore": ["gmicloud"]}


def test_agent_wire_caller_cannot_select_excluded_provider(monkeypatch):
    body = _agent_body(monkeypatch, GLOBAL, {"only": ["gmicloud"]})
    assert "only" not in body["provider"]
    assert body["provider"]["ignore"] == ["gmicloud"]


def test_agent_wire_pin_cannot_select_excluded_provider(monkeypatch):
    import sys
    from providers import get_provider_profile
    profile_mod = sys.modules[type(get_provider_profile("openrouter")).__module__]
    pins = dict(profile_mod.OPENROUTER_ENDPOINT_PINS)
    pins[MODEL] = (MODEL, ["gmicloud", "anthropic"])
    monkeypatch.setattr(profile_mod, "OPENROUTER_ENDPOINT_PINS", pins, raising=True)
    body = _agent_body(monkeypatch, GLOBAL, None)
    assert body["provider"]["only"] == ["anthropic"]
    assert body["provider"]["ignore"] == ["gmicloud"]


def test_agent_wire_legitimate_selection_survives(monkeypatch):
    body = _agent_body(monkeypatch, GLOBAL, {"only": ["anthropic"], "sort": "latency"})
    assert body["provider"] == {"only": ["anthropic"], "sort": "latency", "ignore": ["gmicloud"]}


def test_agent_wire_unchanged_without_exclusions(monkeypatch):
    body = _agent_body(monkeypatch, {}, {"only": ["anthropic"], "sort": "price"})
    assert body["provider"] == {"only": ["anthropic"], "sort": "price"}


def test_agent_wire_no_provider_object_without_prefs_or_exclusions(monkeypatch):
    body = _agent_body(monkeypatch, {}, None)
    assert "provider" not in body


# --- agent preference source (covers the legacy transport path) --------------


class _Agent:
    model = MODEL
    providers_allowed = None
    providers_ignored = None
    providers_order = None
    provider_sort = None
    provider_require_parameters = False
    provider_data_collection = None


def _agent_prefs(monkeypatch, routing, **attrs):
    from agent.chat_completion_helpers import _provider_preferences_for_agent
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"provider_routing": routing}, raising=True
    )
    agent = _Agent()
    for key, value in attrs.items():
        setattr(agent, key, value)
    return _provider_preferences_for_agent(agent)


def test_agent_prefs_per_model_cannot_erase_global(monkeypatch):
    prefs = _agent_prefs(monkeypatch, {"ignore": ["gmicloud"], "models": {MODEL: {"ignore": []}}})
    assert prefs["ignore"] == ["gmicloud"]


def test_agent_prefs_per_model_only_cannot_select_excluded(monkeypatch):
    prefs = _agent_prefs(monkeypatch, {"ignore": ["gmicloud"], "models": {MODEL: {"only": ["gmicloud"]}}})
    assert "only" not in prefs
    assert prefs["ignore"] == ["gmicloud"]


def test_agent_prefs_constructor_ignore_is_added_to_global(monkeypatch):
    prefs = _agent_prefs(monkeypatch, GLOBAL, providers_ignored=["wafer"])
    assert prefs["ignore"] == ["wafer", "gmicloud"]


def test_agent_prefs_unchanged_without_exclusions(monkeypatch):
    prefs = _agent_prefs(monkeypatch, {}, providers_ignored=["wafer"], provider_sort="price")
    assert prefs == {"ignore": ["wafer"], "sort": "price"}
