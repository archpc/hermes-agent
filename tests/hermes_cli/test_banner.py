"""Tests for banner toolset name normalization and skin color usage."""

from threading import Event
from unittest.mock import patch

from rich.console import Console

from hermes_cli import banner
from tools import schemas as tool_schemas
import tools.mcp.discovery

def test_banner_snapshot_accepts_bom_without_weakening_freshness(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(banner, "get_git_banner_state", lambda: None)
    monkeypatch.setattr(banner, "get_available_skills", lambda: {"notes": ["café"]})
    tools = [{"function": {"name": "read_file"}}]
    banner.save_banner_snapshot(tools, ["file"], {}, {"read_file": "file"})
    path = banner._banner_snapshot_path()
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    expected = json.loads(raw)
    path.write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8-sig")
    assert banner.load_banner_snapshot(["file"]) == expected
    assert banner.load_banner_snapshot(["web"]) is None
    (tmp_path / "config.yaml").write_text("display: {skin: mono}", encoding="utf-8")
    assert banner.load_banner_snapshot(["file"]) is None

def test_cprint_falls_back_to_plain_print_when_prompt_toolkit_has_no_console(capsys):
    with patch(
        "prompt_toolkit.print_formatted_text",
        side_effect=RuntimeError("no console screen buffer"),
    ):
        banner.cprint("fallback text")

    assert capsys.readouterr().out == "fallback text\n"

def test_empty_model_shows_no_model_configured(tmp_path, monkeypatch):
    """The banner prints before credentials resolve; with no model it says so rather than guessing."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    with (
        patch.object(tool_schemas, "check_tool_availability", return_value=([], [])),
        patch.object(banner, "get_available_skills", return_value={}),
        patch.object(banner, "get_update_result", return_value=None),
        patch.object(banner, "format_banner_version_label", return_value="test"),
        patch.object(banner, "get_latest_release_tag", return_value=None),
        patch.object(tools.mcp.discovery, "get_mcp_status", return_value=[]),
    ):
        console = Console(record=True, force_terminal=False, color_system=None, width=160)
        banner.build_welcome_banner(console=console, model="", cwd="/tmp/project", tools=[],
                                    enabled_toolsets=[], provider="auto")
    assert "no model configured" in console.export_text()


def test_build_welcome_banner_does_not_center_pad_hero_art():
    """A braille hero relies on its own U+2800 padding for symmetry; Rich centering inserts
    ASCII spaces around the left column and distorts the silhouette (#9879). The hero line
    must start flush at the column start."""
    import io
    from types import SimpleNamespace

    skin = SimpleNamespace(banner_hero="[green]\u2800X[/]", banner_logo="")
    buf = io.StringIO()
    with (
        patch.object(tool_schemas, "check_tool_availability", return_value=([], [])),
        patch.object(banner, "get_available_skills", return_value={}),
        patch.object(banner, "get_update_result", return_value=None),
        patch.object(banner, "format_banner_version_label", return_value="test"),
        patch.object(banner, "get_latest_release_tag", return_value=None),
        patch.object(tools.mcp.discovery, "get_mcp_status", return_value=[]),
        patch.object(banner, "_active_skin", return_value=skin),
    ):
        console = Console(file=buf, force_terminal=False, color_system=None, width=80)
        banner.build_welcome_banner(console=console, model="m", cwd="/tmp", tools=[],
                                    get_toolset_for_tool=lambda _: None)

    hero_line = next(line for line in buf.getvalue().splitlines() if "\u2800X" in line)
    assert hero_line.startswith("\u2502  \u2800X"), repr(hero_line)


def test_baked_banner_uses_live_identity(monkeypatch):
    from hermes_cli import banner, version_info

    monkeypatch.setattr(version_info, "get_code_identity", lambda: {"short_sha": "a1b2c3d4"})
    assert banner._baked_banner_state() == {"upstream": "a1b2c3d4", "local": "a1b2c3d4", "ahead": 0}


def test_banner_uses_owner_inventory_without_probing_mcp(monkeypatch):
    def unexpected():
        raise AssertionError('must use MCP owner snapshot')

    monkeypatch.setattr(banner, '_mcp_configured', unexpected)
    monkeypatch.setattr(banner, '_active_profile_name', lambda: 'fixture')
    monkeypatch.setattr(banner, 'format_banner_version_label', lambda: 'test')
    monkeypatch.setattr(banner, 'get_latest_release_tag', lambda: None)
    monkeypatch.setattr(banner, 'get_update_result', lambda **_: 0)
    console = Console(record=True, force_terminal=False, width=140)
    banner.build_welcome_banner(
        console, 'fake-model', '/project',
        tools=[{'function': {'name': 'fixture_tool'}}], skills_by_category={'test': ['fixture_skill']},
        mcp_status=[{'name': 'up', 'connected': True, 'status': 'connected'},
                    {'name': 'down', 'status': 'failed', 'transport': 'stdio', 'error': 'Fixture error'},
                    {'name': 'new', 'status': 'configured'}],
    )
    output = console.export_text()
    assert '1 tool · 1 skill' in output
    assert 'Profile: fixture' in output
    assert 'MCP: 1 of 3 configured connected' in output
    assert 'could not connect' in output and 'hermes mcp test -- down' in output
    assert 'fixture_tool' not in output and 'fixture_skill' not in output


def test_model_stack_banner_uses_session_override_and_configured_roles(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "model: {default: vendor/configured-main, provider: nous}\n"
        "delegation: {model: vendor/delegate, provider: openrouter, reasoning_effort: low}\n"
        "auxiliary:\n"
        "  review: {model: 'local/reviewer[beta]', provider: custom}\n"
        "  compression: {model: vendor/summarizer, provider: nous, reasoning_effort: false}\n"
        "  vision: {model: '', provider: auto}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(banner, "format_banner_version_label", lambda: "test")
    monkeypatch.setattr(banner, "get_latest_release_tag", lambda: None)
    done = Event()
    done.set()
    monkeypatch.setattr(banner, "_update_check_done", done)
    monkeypatch.setattr(banner, "get_update_result", lambda **_: None)
    console = Console(record=True, force_terminal=False, color_system=None, width=160)
    banner.build_welcome_banner(
        console=console, model="vendor/session-override", provider="nous", cwd="/tmp/project",
        availability={}, get_toolset_for_tool=lambda _: None, skills_by_category={},
        reasoning_config={"effort": "high"},
    )
    output = console.export_text()
    assert "Main: nous · vendor/session-override @ high" in output
    assert "vendor/configured-main" not in output
    assert "Delegation: openrouter · vendor/delegate @ low" in output
    assert "Review: custom · local/reviewer[beta] @ low" in output
    assert "Compression: nous · vendor/summarizer @ off" in output
    assert "Vision: auto-resolved" in output
    assert output.index("Main:") < output.index("Vision:") < output.index("/tmp/project")
    assert "/tools · /skills · /plugins" in output
    assert "/find" not in output
    assert "0 tools · 0 skills" in output
    assert "Available Tools" not in output and "Available Skills" not in output
    assert "Nous Research" not in output


def test_empty_tools_with_skills_enabled_does_not_zero_skills(monkeypatch):
    """Blocker 1: tools=[] with enabled_toolsets=['skills'] or None must preserve skills count."""
    monkeypatch.setattr(banner, "format_banner_version_label", lambda: "test")
    monkeypatch.setattr(banner, "get_latest_release_tag", lambda: None)
    monkeypatch.setattr(banner, "get_update_result", lambda **_: None)
    monkeypatch.setattr(banner, "_mcp_configured", lambda: False)
    monkeypatch.setattr(banner, "get_available_skills", lambda: {"cat": ["s1", "s2"]})

    for enabled in (["skills"], None):
        console = Console(record=True, force_terminal=False, color_system=None, width=140)
        banner.build_welcome_banner(
            console=console, model="m", cwd="/tmp/project", tools=[],
            enabled_toolsets=enabled,
        )
        assert "0 tools · 2 skills" in console.export_text()


def test_catalog_tool_count_overrides_collapsed_tool_list(monkeypatch):
    """Pre-assembly catalog_tool_count drives the banner tool count even when tools is collapsed."""
    monkeypatch.setattr(banner, "format_banner_version_label", lambda: "test")
    monkeypatch.setattr(banner, "get_latest_release_tag", lambda: None)
    monkeypatch.setattr(banner, "get_update_result", lambda **_: None)
    monkeypatch.setattr(banner, "_mcp_configured", lambda: False)
    console = Console(record=True, force_terminal=False, color_system=None, width=140)
    banner.build_welcome_banner(
        console=console, model="m", cwd="/tmp/project",
        tools=[{"function": {"name": "tool_search"}}],
        catalog_tool_count=42,
        skills_by_category={},
    )
    assert "42 tools · 0 skills" in console.export_text()


def test_mcp_denominator_excludes_disabled_and_platform_excluded(monkeypatch):
    """Blocker 2: disabled and platform_excluded MCP servers are excluded from the denominator."""
    monkeypatch.setattr(banner, "format_banner_version_label", lambda: "test")
    monkeypatch.setattr(banner, "get_latest_release_tag", lambda: None)
    monkeypatch.setattr(banner, "get_update_result", lambda **_: None)
    console = Console(record=True, force_terminal=False, color_system=None, width=140)
    banner.build_welcome_banner(
        console=console, model="m", cwd="/tmp/project",
        tools=[], skills_by_category={},
        mcp_status=[
            {"name": "up", "connected": True, "status": "connected", "transport": "stdio"},
            {"name": "off", "connected": False, "disabled": True, "status": "disabled", "transport": "stdio"},
            {"name": "plat", "connected": False, "status": "platform_excluded", "transport": "stdio"},
            {"name": "down", "connected": False, "status": "failed", "transport": "stdio", "error": "boom"},
        ],
    )
    output = console.export_text()
    assert "MCP: 1 of 2 configured connected" in output
    assert "could not connect" in output and "hermes mcp test -- down" in output


def test_mcp_line_omitted_when_only_disabled_or_platform_excluded(monkeypatch):
    """Blocker 2: omit MCP line when 0 active servers remain."""
    monkeypatch.setattr(banner, "format_banner_version_label", lambda: "test")
    monkeypatch.setattr(banner, "get_latest_release_tag", lambda: None)
    monkeypatch.setattr(banner, "get_update_result", lambda **_: None)
    console = Console(record=True, force_terminal=False, color_system=None, width=140)
    banner.build_welcome_banner(
        console=console, model="m", cwd="/tmp/project",
        tools=[], skills_by_category={},
        mcp_status=[
            {"name": "off", "connected": False, "disabled": True, "status": "disabled", "transport": "stdio"},
            {"name": "plat", "connected": False, "status": "platform_excluded", "transport": "stdio"},
        ],
    )
    assert "MCP:" not in console.export_text()


def test_stale_empty_mcp_status_in_gateway_inventory_allows_live_probe(monkeypatch):
    """Blocker 2: empty mcp_servers=[] in gateway snapshot must not suppress _probe_mcp_status()."""
    from hermes_cli.gateway_session_store import GatewaySessionStore

    store = GatewaySessionStore.__new__(GatewaySessionStore)
    store.current = {
        "info": {
            "tools": {"file": ["read_file"]},
            "mcp_servers": [],
            "skills": {},
            "enabled_toolsets": ["file"],
        }
    }
    inv = store.banner_inventory()
    assert inv["mcp_status"] is None

    monkeypatch.setattr(banner, "format_banner_version_label", lambda: "test")
    monkeypatch.setattr(banner, "get_latest_release_tag", lambda: None)
    monkeypatch.setattr(banner, "get_update_result", lambda **_: None)
    monkeypatch.setattr(banner, "_mcp_configured", lambda: True)
    monkeypatch.setattr(
        banner, "_probe_mcp_status",
        lambda: [{"name": "live", "connected": True, "status": "connected", "transport": "stdio"}],
    )
    console = Console(record=True, force_terminal=False, color_system=None, width=140)
    banner.build_welcome_banner(
        console=console, model="m", cwd="/tmp/project",
        tools=inv["tools"], mcp_status=inv["mcp_status"],
        skills_by_category=inv["skills_by_category"],
        enabled_toolsets=inv["enabled_toolsets"],
    )
    assert "MCP: 1 of 1 configured connected" in console.export_text()


def test_session_inventory_preserves_assembled_tools_and_adds_catalog_tool_count(monkeypatch):
    """session_inventory keeps assembled tools while computing pre-assembly catalog_tool_count."""
    from types import SimpleNamespace
    from gateway import session_local_inventory as sli

    assembled = [{"function": {"name": "tool_search"}}]
    catalog = [
        {"function": {"name": "read_file"}},
        {"function": {"name": "mcp_a_1"}},
        {"function": {"name": "mcp_a_2"}},
    ]

    def fake_get_tool_definitions(*, enabled_toolsets=None, disabled_toolsets=None,
                                  quiet_mode=False, skip_tool_search_assembly=False):
        return catalog if skip_tool_search_assembly else assembled

    monkeypatch.setattr("tools.schemas.get_tool_definitions", fake_get_tool_definitions)
    monkeypatch.setattr("tools.schemas.get_toolset_for_tool", lambda name: "mcp" if name.startswith("mcp") else "core")
    monkeypatch.setattr("gateway.session_authorities.owner_scope", lambda _a: __import__("contextlib").nullcontext())
    monkeypatch.setattr("tui_gateway.git_probe.branch", lambda _cwd: "")
    monkeypatch.setattr(sli, "_project", lambda _cwd: None)
    monkeypatch.setattr("tools.mcp.discovery.get_mcp_status", list)
    monkeypatch.setattr("hermes_cli.banner.compute_toolset_availability", lambda _e: {})
    monkeypatch.setattr("hermes_cli.banner.get_available_skills", dict)
    monkeypatch.setattr(sli, "_start_update_prefetch", lambda: None)

    policy = SimpleNamespace(
        source="tui",
        platform="cli",
        config=lambda _a, secrets=False: {"model": {"provider": "nous"}},
        current_toolsets=lambda _c: ["file", "mcp_a"],
    )
    info = sli.session_inventory(authority=object(), policy=policy, agent=None, cwd="")
    assert info["tools"] == {"core": ["tool_search"]}
    assert info["catalog_tool_count"] == 3
