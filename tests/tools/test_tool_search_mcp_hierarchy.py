"""Regression fixtures for lazy hierarchical MCP discovery (WS1).

Established before implementation to verify:
1. Large MCP servers (>10 tools) auto-collapse to summary mode even when names fit in max_tokens.
2. Small MCP servers (<=10 tools) retain full/names listing.
3. Summary lines include deterministic domain keywords for BM25 discovery and byte-stable caching.
4. Full BM25 recall (search_catalog) and schema resolution remain intact for collapsed servers.
"""

from __future__ import annotations

from typing import Any


def _td(name: str, description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        },
    }


def _register_mcp(server: str, specs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    from tools.registry import registry

    defs = []
    toolset = f"mcp-{server}"
    for name, desc in specs:
        full_name = f"mcp__{server}__{name}"
        td = _td(full_name, desc)
        registry.register(name=full_name, handler=lambda args, **kw: "{}", schema=td, toolset=toolset)
        defs.append(td)
    return defs


def test_large_mcp_server_auto_collapses_while_small_server_stays_expanded():
    from tools.tool_search_catalog import build_catalog_listing_with_form

    large_specs = [
        (f"decompile_binary_{i:02d}", f"Analyze and decompile Mach-O binary function {i}.")
        for i in range(25)
    ]
    small_specs = [
        ("ping", "Ping the small diagnostic server."),
        ("status", "Check small server status."),
    ]
    defs = _register_mcp("bigmcp", large_specs) + _register_mcp("smallmcp", small_specs)

    text, form = build_catalog_listing_with_form(defs, max_tokens=4000)

    assert text is not None
    assert form in {"mixed", "groups"}
    assert "bigmcp (25 tools" in text
    assert "mcp__bigmcp__decompile_binary_00" not in text
    assert "mcp__smallmcp__ping" in text
    assert "mcp__smallmcp__status" in text


def test_summary_lines_are_byte_deterministic_and_include_domain_keywords():
    from tools.tool_search_catalog import build_catalog_listing_with_form

    parallels_specs = [
        ("parallels_list_vms", "List all Parallels virtual machines."),
        ("parallels_vm_start", "Start a Parallels VM."),
        ("parallels_vm_stop", "Stop a Parallels VM."),
        ("parallels_vm_snapshot_create", "Create a VM snapshot."),
        ("parallels_vm_snapshot_list", "List VM snapshots."),
        ("parallels_vm_capture", "Capture VM screen image."),
        ("parallels_vm_exec", "Execute a command inside a VM."),
        ("parallels_vm_info", "Inspect VM configuration and state."),
        ("parallels_vm_clone", "Clone an existing VM."),
        ("parallels_vm_pause", "Pause a running VM."),
        ("parallels_vm_resume", "Resume a paused VM."),
        ("parallels_vm_suspend", "Suspend a running VM."),
    ]
    defs = _register_mcp("paratest", parallels_specs)

    t1, f1 = build_catalog_listing_with_form(defs, max_tokens=4000)
    t2, f2 = build_catalog_listing_with_form(list(reversed(defs)), max_tokens=4000)

    assert t1 is not None and t1 == t2 and f1 == f2
    assert "paratest (12 tools" in t1
    # Deterministic domain keywords derived from tool names/descriptions
    lower = t1.lower()
    assert any(k in lower for k in ("vm", "snapshot", "parallels"))


def test_bm25_recall_preserved_for_collapsed_mcp_servers():
    from tools.tool_search_catalog import build_catalog, search_catalog

    specs = [
        ("analyze_function", "Decompile and analyze a native binary function."),
        ("inspect_macho", "Inspect Mach-O headers, load commands, and segments."),
        ("start_frida_session", "Attach Frida instrumentation to a running process."),
        ("list_adb_devices", "List connected Android ADB devices."),
        ("inspect_pcap_capture", "Inspect network packet capture fields."),
    ] + [(f"extra_op_{i:02d}", f"Auxiliary binary inspection helper {i}.") for i in range(15)]
    defs = _register_mcp("reatest", specs)
    catalog = build_catalog(defs)

    hits_macho = [h.name for h in search_catalog(catalog, "macho binary", limit=5)]
    hits_frida = [h.name for h in search_catalog(catalog, "frida process", limit=5)]
    hits_adb = [h.name for h in search_catalog(catalog, "android adb devices", limit=5)]

    assert "mcp__reatest__inspect_macho" in hits_macho
    assert "mcp__reatest__start_frida_session" in hits_frida
    assert "mcp__reatest__list_adb_devices" in hits_adb
