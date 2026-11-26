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


def test_threshold_boundary_ten_stays_expanded_eleven_auto_collapses():
    from tools.tool_search_catalog import MCP_AUTO_SUMMARY_THRESHOLD, build_catalog_listing_with_form

    assert MCP_AUTO_SUMMARY_THRESHOLD == 10
    ten_defs = _register_mcp(
        "tenmcp",
        [(f"op_{i:02d}", f"Run tenmcp operation {i}.") for i in range(10)],
    )
    text_10, form_10 = build_catalog_listing_with_form(ten_defs, max_tokens=4000)
    assert text_10 is not None and form_10 == "full"
    assert "mcp__tenmcp__op_00" in text_10

    eleven_defs = _register_mcp(
        "elevenmcp",
        [(f"op_{i:02d}", f"Capture virtual machine snapshot {i}.") for i in range(11)],
    )
    text_11, form_11 = build_catalog_listing_with_form(eleven_defs, max_tokens=4000)
    assert text_11 is not None and form_11 == "groups"
    assert "elevenmcp (11 tools — names not listed; domains:" in text_11
    assert "mcp__elevenmcp__op_00" not in text_11


def test_non_mcp_plugin_group_over_ten_tools_does_not_auto_collapse():
    from tools.registry import registry
    from tools.tool_search_catalog import build_catalog_listing_with_form

    defs = []
    for i in range(15):
        name = f"bigplugin_action_{i:02d}"
        td = _td(name, f"Perform plugin action {i}.")
        registry.register(name=name, handler=lambda args, **kw: "{}", schema=td, toolset="bigplugin")
        defs.append(td)

    text, form = build_catalog_listing_with_form(defs, max_tokens=4000)
    assert text is not None and form == "full"
    assert "bigplugin tools (15):" in text
    assert "- bigplugin_action_00: Perform plugin action 0." in text


def test_domain_keywords_exclude_label_and_generic_verbs_with_lex_tiebreak():
    from tools.tool_search_catalog import _extract_domain_keywords, build_catalog_listing_with_form

    specs = [
        ("get_alpha", "Get alpha record."),
        ("list_beta", "List beta record."),
        ("set_gamma", "Set gamma record."),
        ("get_delta", "Get delta record."),
        ("list_epsilon", "List epsilon record."),
        ("set_zeta", "Set zeta record."),
        ("get_eta", "Get eta record."),
        ("list_theta", "List theta record."),
        ("get_iota", "Get iota record."),
        ("list_kappa", "List kappa record."),
        ("set_parallels", "Set parallels record."),
    ]
    defs = _register_mcp("parallels", specs)
    text, form = build_catalog_listing_with_form(defs, max_tokens=4000)
    assert text is not None and form == "groups"
    # Server label ("parallels") and generic verbs ("get", "list", "set") must be excluded
    # from the extracted domain keywords, and equal-frequency ties break lexicographically.
    kw = _extract_domain_keywords(
        "parallels",
        [(f"mcp__parallels__{n}", d) for n, d in specs],
    )
    assert "parallels" not in kw
    assert not any(v in kw for v in ("get", "list", "set"))
    assert kw[0] == "record"
    assert kw[1:] == sorted(kw[1:])
    assert len(kw) <= 8


def test_collapsed_mcp_tools_still_describe_and_resolve():
    import json
    from tools.tool_search import (
        dispatch_tool_describe,
        dispatch_tool_search,
        resolve_underlying_call,
    )

    specs = [
        ("inspect_macho", "Inspect Mach-O headers and load commands."),
        ("decompile_binary", "Decompile a native binary function."),
    ] + [(f"aux_helper_{i:02d}", f"Auxiliary helper {i}.") for i in range(12)]
    defs = _register_mcp("reatest_e2e", specs)

    search_res = json.loads(dispatch_tool_search(
        {"queries": ["macho headers"], "limit": 5},
        current_tool_defs=defs,
    ))
    assert "mcp__reatest_e2e__inspect_macho" in search_res["results"][0]["matches"]

    describe_res = json.loads(dispatch_tool_describe(
        {"names": ["mcp__reatest_e2e__inspect_macho"]},
        current_tool_defs=defs,
    ))
    assert "mcp__reatest_e2e__inspect_macho" in describe_res["tools"]

    resolved_name, resolved_args, err = resolve_underlying_call({
        "name": "mcp__reatest_e2e__inspect_macho",
        "arguments": {},
    })
    assert err is None
    assert resolved_name == "mcp__reatest_e2e__inspect_macho"
    assert resolved_args == {}
