"""Offline regression tests for MCP discovery diagnostics and tool_search platform-excluded reporting."""

from __future__ import annotations

import json
import types

from tools.mcp import client as mcp_client
from tools.mcp import discovery as disc
from tools.registry import registry
from tools.deferral import ToolSearchConfig, dispatch_tool_search


def _td(name: str, desc: str = "fixture") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": {}},
        },
    }


def test_get_mcp_status_distinguishes_all_diagnostic_states(monkeypatch):
    monkeypatch.setattr(mcp_client, "_servers", {})
    monkeypatch.setattr(mcp_client, "_server_connecting", set())
    monkeypatch.setattr(mcp_client, "_server_connect_errors", {})
    monkeypatch.setattr(mcp_client, "_server_platform_excluded", {})
    monkeypatch.setattr(mcp_client, "_lazy_server_configs", {})
    monkeypatch.setattr(mcp_client, "_lazy_server_tool_names", {})
    monkeypatch.setattr(mcp_client, "_mcp_tool_server_names", {})

    live_server = types.SimpleNamespace(
        session=object(),
        _registered_tool_names=["mcp__live__ping"],
        _tools=[],
        _sampling=None,
        _park_reason=None,
        _auth_park=None,
    )
    mcp_client._servers["live"] = live_server
    mcp_client._server_scope_keys["live"] = None
    mcp_client._mcp_tool_server_names["mcp__live__ping"] = "live"
    mcp_client._server_connect_errors["failed_srv"] = "connection refused"
    mcp_client._server_platform_excluded[None] = {"fastmail"}

    configured = {
        "live": {"command": "echo", "enabled": True},
        "disabled_srv": {"command": "echo", "enabled": False},
        "fastmail": {"url": "https://api.fastmail.com/mcp", "enabled": True},
        "failed_srv": {"command": "echo", "enabled": True},
        "untried": {"command": "echo", "enabled": True},
    }
    by_name = {row["name"]: row for row in disc.get_mcp_status(configured)}

    assert by_name["live"]["status"] == "connected"
    assert by_name["live"]["configured"] is True
    assert by_name["live"]["enabled"] is True
    assert by_name["live"]["platform_excluded"] is False
    assert by_name["live"]["initialization_failed"] is False
    assert by_name["live"]["registered"] is True

    assert by_name["disabled_srv"]["status"] == "disabled"
    assert by_name["disabled_srv"]["configured"] is True
    assert by_name["disabled_srv"]["enabled"] is False
    assert by_name["disabled_srv"]["platform_excluded"] is False
    assert by_name["disabled_srv"]["initialization_failed"] is False
    assert by_name["disabled_srv"]["registered"] is False

    assert by_name["fastmail"]["status"] == "platform_excluded"
    assert by_name["fastmail"]["configured"] is True
    assert by_name["fastmail"]["enabled"] is True
    assert by_name["fastmail"]["platform_excluded"] is True
    assert by_name["fastmail"]["initialization_failed"] is False
    assert by_name["fastmail"]["registered"] is False

    assert by_name["failed_srv"]["status"] == "failed"
    assert by_name["failed_srv"]["configured"] is True
    assert by_name["failed_srv"]["enabled"] is True
    assert by_name["failed_srv"]["platform_excluded"] is False
    assert by_name["failed_srv"]["initialization_failed"] is True
    assert by_name["failed_srv"]["registered"] is False

    assert by_name["untried"]["status"] == "configured"
    assert by_name["untried"]["configured"] is True
    assert by_name["untried"]["enabled"] is True
    assert by_name["untried"]["platform_excluded"] is False
    assert by_name["untried"]["initialization_failed"] is False
    assert by_name["untried"]["registered"] is False


def test_discover_mcp_tools_records_and_clears_platform_excluded(monkeypatch):
    servers = {
        "fastmail": {"url": "https://api.fastmail.com/mcp", "enabled": True},
        "disabled_srv": {"command": "echo", "enabled": False},
    }
    monkeypatch.setattr(disc._config, "_load_mcp_config", lambda: servers)
    monkeypatch.setattr(mcp_client, "_servers", {})
    monkeypatch.setattr(mcp_client, "_server_connecting", set())
    monkeypatch.setattr(mcp_client, "_server_connect_errors", {})
    monkeypatch.setattr(mcp_client, "_server_platform_excluded", {})
    monkeypatch.setattr(mcp_client, "_ensure_mcp_sdk", lambda: False)

    # Even when all MCP servers are filtered out before SDK import, fastmail is recorded as platform_excluded
    assert disc.discover_mcp_tools(allowed_mcp_names=["terminal"]) == []
    by_name = {row["name"]: row for row in disc.get_mcp_status(servers)}
    assert by_name["fastmail"]["status"] == "platform_excluded"
    assert by_name["disabled_srv"]["status"] == "disabled"

    # Unfiltered discovery clears platform_excluded
    assert disc.discover_mcp_tools(allowed_mcp_names=None) == []
    by_name = {row["name"]: row for row in disc.get_mcp_status(servers)}
    assert by_name["fastmail"]["status"] == "configured"


def test_tool_search_reports_platform_excluded_server_without_widening_allowlist(monkeypatch):
    monkeypatch.setattr(
        disc,
        "get_mcp_status",
        lambda *a, **k: [
            {
                "name": "fastmail",
                "transport": "http",
                "tools": 0,
                "connected": False,
                "disabled": False,
                "status": "platform_excluded",
                "configured": True,
                "enabled": True,
                "platform_excluded": True,
                "initialization_failed": False,
                "registered": False,
            }
        ],
    )
    connected_td = _td("mcp__rea__inspect", "Inspect binary with REA.")
    registry.register(
        name="mcp__rea__inspect",
        handler=lambda args, **kwargs: "{}",
        schema=connected_td,
        toolset="mcp-rea",
    )
    try:
        cfg = ToolSearchConfig(
            enabled="on",
            threshold_pct=50.0,
            search_default_limit=10,
            max_search_limit=50,
            defer_tools=frozenset({"mcp__rea__inspect"}),
        )
        result = json.loads(
            dispatch_tool_search(
                {"queries": ["fastmail"]},
                current_tool_defs=[connected_td],
                config=cfg,
            )
        )
    finally:
        registry.deregister("mcp__rea__inspect")

    [group] = result["results"]
    assert group["matches"] == []
    assert result["total_available"] == 1  # explicit allowlist preserved
    assert group["available_sources"] == [{"name": "rea", "tool_count": 1}]
    assert group["platform_excluded_sources"] == [
        {"name": "fastmail", "transport": "http", "status": "platform_excluded"}
    ]
    assert "allowlist" in group["hint"]


def test_shutdown_clears_platform_excluded_per_scope_and_wildcard(monkeypatch):
    from tools.mcp import lifecycle

    monkeypatch.setattr(mcp_client, "_servers", {})
    monkeypatch.setattr(mcp_client, "_server_scope_keys", {})
    monkeypatch.setattr(mcp_client, "_server_tool_scopes", {})
    monkeypatch.setattr(mcp_client, "_server_connecting", set())
    monkeypatch.setattr(mcp_client, "_server_connect_errors", {})
    monkeypatch.setattr(mcp_client, "_server_platform_excluded", {None: {"fastmail"}, "profile_a": {"rea", "parallels"}})

    # Scoped name-only prune removes only that name from that scope
    lifecycle.shutdown_mcp_servers(scope="profile_a", names={"rea"})
    assert mcp_client._server_platform_excluded["profile_a"] == {"parallels"}
    assert mcp_client._server_platform_excluded[None] == {"fastmail"}

    # Full scoped shutdown drops only that scope's exclusion entry
    lifecycle.shutdown_mcp_servers(scope="profile_a")
    assert "profile_a" not in mcp_client._server_platform_excluded
    assert mcp_client._server_platform_excluded[None] == {"fastmail"}

    # Wildcard shutdown clears all scopes
    lifecycle.shutdown_mcp_servers()
    assert mcp_client._server_platform_excluded == {}


def test_scoped_platform_excluded_isolation(monkeypatch):
    monkeypatch.setattr(mcp_client, "_servers", {})
    monkeypatch.setattr(mcp_client, "_server_connecting", set())
    monkeypatch.setattr(mcp_client, "_server_connect_errors", {})
    monkeypatch.setattr(mcp_client, "_server_platform_excluded", {None: {"fastmail"}, "profile_a": {"rea"}})
    monkeypatch.setattr(mcp_client, "_lazy_server_configs", {})
    monkeypatch.setattr(mcp_client, "_lazy_server_tool_names", {})
    monkeypatch.setattr(mcp_client, "_mcp_tool_server_names", {})

    configured = {
        "fastmail": {"url": "https://api.fastmail.com/mcp", "enabled": True},
        "rea": {"command": "echo", "enabled": True},
    }

    monkeypatch.setattr(mcp_client, "_mcp_registry_scope", lambda: None)
    default_status = {r["name"]: r for r in disc.get_mcp_status(configured)}
    assert default_status["fastmail"]["status"] == "platform_excluded"
    assert default_status["rea"]["status"] == "configured"

    monkeypatch.setattr(mcp_client, "_mcp_registry_scope", lambda: "profile_a")
    profile_status = {r["name"]: r for r in disc.get_mcp_status(configured)}
    assert profile_status["fastmail"]["status"] == "configured"
    assert profile_status["rea"]["status"] == "platform_excluded"


def test_tools_enable_disable_configured_mcp_toolset_preserves_allowlist(monkeypatch, capsys):
    from hermes_cli import tools_config as tc
    from hermes_cli import tools_config_mcp as tcm
    from tools import toolsets as ts

    state = {
        "platform_toolsets": {"cli": ["mcp-parallels", "mcp-rea", "terminal", "web"]},
        "mcp_servers": {
            "fastmail": {"url": "https://api.fastmail.com/mcp", "enabled": True},
            "parallels": {"command": "echo", "enabled": True},
            "rea": {"command": "echo", "enabled": True},
            "disabled_srv": {"command": "echo", "enabled": False},
        },
    }
    monkeypatch.setattr(tc, "load_config", lambda: state)
    monkeypatch.setattr(tc, "save_config", lambda cfg: None)

    # Enable mcp-fastmail onto explicit allowlist
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="enable", platform="cli", names=["mcp-fastmail"]))
    assert set(state["platform_toolsets"]["cli"]) == {"mcp-fastmail", "mcp-parallels", "mcp-rea", "terminal", "web"}
    assert "fastmail" in ts._get_platform_tools(state, "cli")

    # Disable mcp-fastmail preserves other explicit MCPs & built-ins
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="disable", platform="cli", names=["mcp-fastmail"]))
    assert set(state["platform_toolsets"]["cli"]) == {"mcp-parallels", "mcp-rea", "terminal", "web"}
    assert "fastmail" not in ts._get_platform_tools(state, "cli")

    # Disabling the last explicit MCP adds no_mcp rather than falling open to all servers
    state["platform_toolsets"]["cli"] = ["mcp-fastmail", "web"]
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="disable", platform="cli", names=["mcp-fastmail"]))
    assert "no_mcp" in state["platform_toolsets"]["cli"]
    assert not ({"fastmail", "parallels", "rea"} & ts._get_platform_tools(state, "cli"))

    # Disabling one MCP from implicit-all materializes the remaining enabled MCPs
    state["platform_toolsets"]["cli"] = ["web"]
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="disable", platform="cli", names=["mcp-fastmail"]))
    resolved = ts._get_platform_tools(state, "cli")
    assert "fastmail" not in resolved
    assert {"parallels", "rea"} <= resolved

    # Globally disabled MCP server is rejected on enable
    capsys.readouterr()
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="enable", platform="cli", names=["mcp-disabled_srv"]))
    out = capsys.readouterr().out
    assert "disabled in mcp_servers" in out
    assert "mcp-disabled_srv" not in state["platform_toolsets"]["cli"]

    # Unknown mcp-* name is still rejected
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="enable", platform="cli", names=["mcp-nonexistent"]))
    out = capsys.readouterr().out
    assert "Unknown toolset 'mcp-nonexistent'" in out


def test_final_mcp_disable_edge_cases_and_no_mcp_persistence(monkeypatch, tmp_path):
    from hermes_cli import tools_config as tc
    from hermes_cli import tools_config_mcp as tcm
    from tools import toolsets as ts

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    # 1. Implicit-all with exactly one enabled server -> disable writes no_mcp, never restores implicit-all
    tc.save_config({
        "platform_toolsets": {"cli": ["terminal", "web"]},
        "mcp_servers": {"fastmail": {"url": "https://api.fastmail.com/mcp", "enabled": True}},
    })
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="disable", platform="cli", names=["mcp-fastmail"]))
    reloaded = tc.load_config()
    assert "no_mcp" in reloaded["platform_toolsets"]["cli"]
    assert "fastmail" not in ts._get_platform_tools(reloaded, "cli")

    # 2. Explicit allowlist with exactly one globally enabled server -> disable writes no_mcp
    tc.save_config({
        "platform_toolsets": {"cli": ["mcp-fastmail", "terminal", "web"]},
        "mcp_servers": {"fastmail": {"url": "https://api.fastmail.com/mcp", "enabled": True}},
    })
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="disable", platform="cli", names=["mcp-fastmail"]))
    reloaded = tc.load_config()
    assert "no_mcp" in reloaded["platform_toolsets"]["cli"]
    assert "fastmail" not in ts._get_platform_tools(reloaded, "cli")

    # 3. no_mcp persists across save/reload AND non-MCP toolset enable/disable
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="disable", platform="cli", names=["terminal"]))
    reloaded = tc.load_config()
    assert "no_mcp" in reloaded["platform_toolsets"]["cli"]
    assert "terminal" not in reloaded["platform_toolsets"]["cli"]
    assert "fastmail" not in ts._get_platform_tools(reloaded, "cli")

    # 4. Re-enable from no_mcp clears no_mcp and enables only the requested MCP server
    tc.save_config({
        "platform_toolsets": {"cli": ["no_mcp", "web"]},
        "mcp_servers": {
            "fastmail": {"url": "https://api.fastmail.com/mcp", "enabled": True},
            "rea": {"command": "echo", "enabled": True},
        },
    })
    tcm.tools_disable_enable_command(types.SimpleNamespace(tools_action="enable", platform="cli", names=["mcp-fastmail"]))
    reloaded = tc.load_config()
    assert "no_mcp" not in reloaded["platform_toolsets"]["cli"]
    assert "mcp-fastmail" in reloaded["platform_toolsets"]["cli"]
    resolved = ts._get_platform_tools(reloaded, "cli")
    assert "fastmail" in resolved
    assert "rea" not in resolved

