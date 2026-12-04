"""Passive capability discovery for the classic CLI. No check functions or handlers run here."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from shlex import quote


@dataclass(frozen=True)
class Capability:
    kind: str
    name: str
    description: str
    category: str
    state: str
    action: str
    aliases: tuple[str, ...] = ()
    ready: bool = False


_WORDS = re.compile(r"[^\W_]+")
_STOP = frozenset("a an the to with for and i can how do my on of in use work manage want".split())
# Common vocabulary differences, not capability names or a parallel inventory.
_TERMS = {"xlsx": "spreadsheet", "workbook": "spreadsheet", "transcription": "transcribe",
          "transcribing": "transcribe", "transcribed": "transcribe", "repo": "repository",
          "company": "business"}
_LIMIT = 6


def _words(text: str) -> tuple[str, ...]:
    return tuple(_WORDS.findall(text.casefold()))


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith('ies'):
        word = word[:-3] + 'y'
    elif len(word) > 4 and word.endswith('s') and not word.endswith(('ss', 'us', 'is')):
        word = word[:-1]
    return _TERMS.get(word, word)


def _similarity(term, words):
    if term in words:
        return 1.0
    if len(term) < 4:
        return 0.0
    return max((ratio for word in words if abs(len(term) - len(word)) <= 2
                if (ratio := SequenceMatcher(None, term, word, autojunk=False).ratio()) >= .80), default=0.0)


def _score(row: Capability, words: tuple[str, ...], terms: tuple[str, ...]) -> float:
    labels = (row.name, *row.aliases)
    if words in tuple(map(_words, labels)):
        return 100.0
    label_words = {_stem(word) for label in labels for word in _words(label)}
    description = {_stem(w) for w in _words(row.description)}
    category = {_stem(w) for w in _words(row.category)}
    scores = [max(5 * _similarity(term, label_words),
                  3 * _similarity(term, description), 2 * _similarity(term, category)) for term in terms]
    matches = sum(score > 0 for score in scores)
    if matches == 0 or (len(terms) > 2 and matches * 2 < len(terms)):
        return 0.0
    if len(terms) > 1 and matches == 1 and terms[-1] not in label_words | description:
        return 0.0
    if len(terms) == 1 and max(scores) < 3:
        return 0.0  # weak fuzzy descriptions/categories are not a useful single-word answer
    return sum(scores) / len(terms) + (2 if matches == len(terms) else 0)


def rank(rows, query):
    words = _words(query)
    terms = tuple(dict.fromkeys(_stem(word) for word in words if word not in _STOP)) or words
    if not terms:
        return []
    scored = [(score, row) for row in rows if (score := _score(row, words, terms))]
    scored.sort(key=lambda pair: (-pair[0], not pair[1].ready, pair[1].name.casefold(), pair[1].kind))
    return [row for _, row in scored]


def _live_mcp_statuses() -> dict[str, str]:
    try:
        from tools.mcp.discovery import get_mcp_status
        return {str(row["name"]): str(row["status"]) for row in get_mcp_status() if row.get("name")}
    except Exception:
        return {}


def registered_tools(enabled, disabled):
    """Project the existing registry and selection rules without running readiness checks."""
    from tools.registry import get_cached_check_fn_result, registry

    # Importing model_tools cold would discover and load plugins. A live owner has
    # already loaded it for its session inventory. Otherwise selection is unknown.
    schemas_mod = sys.modules.get('tools.schemas') or sys.modules.get('model_tools')
    select = getattr(schemas_mod, '_select_tool_names', None)
    selected = select(enabled, disabled, quiet_mode=True) if select else None
    mcp_statuses = _live_mcp_statuses()
    for name in registry.get_all_tool_names():
        entry = registry.get_entry(name)
        if entry is None:
            continue
        verdict = get_cached_check_fn_result(entry.check_fn) if entry.check_fn else True
        state = ('unknown' if selected is None else 'not enabled' if name not in selected else 'registered' if verdict is True
                 else 'unavailable' if verdict is False else 'unchecked')
        if entry.toolset.startswith('mcp-'):
            mcp_status = mcp_statuses.get(entry.toolset[4:])
            if mcp_status in ('failed', 'disabled', 'platform_excluded', 'connecting'):
                state = f'mcp_{mcp_status}'
            elif mcp_status == 'lazy' and state != 'not enabled':
                state = 'mcp_lazy'
            elif mcp_status == 'connected' and state == 'registered':
                state = 'mcp_connected'
        yield {'name': name, 'description': str(entry.schema.get('description') or entry.description or ''),
               'toolset': entry.toolset, 'state': state}


def _commands(cli):
    from hermes_cli import commands
    from hermes_cli.gateway_cli_commands import REFUSED

    for cmd in commands.COMMAND_REGISTRY:
        name = '/' + cmd.name
        if cmd.gateway_only or cmd.name in REFUSED or cli._slash_handler(cmd.name) is None:
            continue
        available = cli._command_available(name)
        yield Capability('Command', name, cmd.describe(), cmd.category,
                         'Available' if available else 'Not available on this route',
                         '/help ' + cmd.name, cmd.aliases, available)


def _tools(cli):
    from hermes_cli.gateway_tools_notify import gateway_store
    from hermes_cli.gateway_client import GatewayClientError

    store = gateway_store(cli)
    if store is None:
        return list(registered_tools(cli.enabled_toolsets, cli.disabled_toolsets)), False
    try:
        result = store.connection.call('tools.show', session_id=cli.session_id, metadata_only=True) or {}
        if isinstance(result.get('registrations'), list):
            return result['registrations'], False
    except GatewayClientError:
        pass
    # Never fall back to the probing /tools RPC or to another process's registry.
    inventory = store.banner_inventory() or {}
    toolset_of = inventory.get('get_toolset_for_tool', lambda _: '')
    return [{'name': name, 'description': '', 'toolset': toolset_of(name) or '', 'state': 'snapshot'}
            for tool in inventory.get('tools', []) if (name := tool['function']['name'])], True


def _tool_capabilities(rows):
    states = {
        'registered': 'Selected · registered',
        'unchecked': 'Selected · Availability not checked',
        'unavailable': 'Selected · Readiness check failed',
        'not enabled': 'Registered · Not enabled',
        'snapshot': 'Startup snapshot · Not rechecked',
        'unknown': 'Registered · Selection unknown',
        'mcp_connected': 'Selected · MCP connected',
        'mcp_lazy': 'Selected · Lazy (connects on first use)',
        'mcp_connecting': 'MCP server connecting',
        'mcp_failed': 'MCP server failed',
        'mcp_disabled': 'MCP server disabled',
        'mcp_platform_excluded': 'MCP server excluded on this platform',
    }
    for row in rows:
        category, status, name = row['toolset'], row['state'], row['name']
        mcp = category.startswith('mcp-')
        state = states.get(status, 'Availability unknown')
        if mcp and status == 'registered':
            state += ' · Connection not checked'
        ready = status in ('registered', 'mcp_connected', 'mcp_lazy') and (not mcp or status != 'registered')
        action = f'Ask Hermes to use {name}' if ready else ('hermes mcp list' if mcp else '/help tools')
        yield Capability('MCP tool' if mcp else 'Tool', name, row['description'], category, state, action, ready=ready)


def _skills(inventory, tool_rows):
    from tools.skills_tool import find_all_skills

    # Passive read-only scan: never write quarantine scan caches to disk during search.
    live = {s['name']: s for s in find_all_skills(write_quarantine_cache=False)}
    enabled = {n for names in inventory.get('skills_by_category', {}).values() for n in names}
    gateway_owned = 'skills_by_category' in inventory
    skill_tool = any(row['name'] == 'skill_view' and row['state'] == 'registered' for row in tool_rows)
    installed = find_all_skills(skip_disabled=True, write_quarantine_cache=False)
    for skill in installed:
        name = skill['name']
        listed = name in (enabled if gateway_owned else live)
        ready = listed and skill_tool
        action = '/help skills' if not ready else f'Ask Hermes to use the {name} skill'
        yield Capability('Skill', name, skill.get('description') or '', skill.get('category') or '',
                         'Available via skill_view' if ready else 'Installed · Not verified available in this session',
                         action, ready=ready)
    # The session can carry skills from a different workspace. Do not confuse missing local
    # descriptions with missing gateway registrations.
    for name in sorted(enabled - {s['name'] for s in installed}):
        yield Capability('Skill', name, '', '', 'Session snapshot · Installation not rechecked',
                         f'Ask Hermes to use the {name} skill' if skill_tool else '/help skills', ready=skill_tool)


def _plugins(include_catalog):
    from hermes_cli import plugins_cmd as plugins

    enabled, disabled, active = plugins._get_enabled_set(), plugins._get_disabled_set(), plugins._category_active_names()
    entries = plugins._discover_all_plugins()
    if include_catalog:
        from hermes_cli.plugin_catalog import load_catalog
        known = {value for entry in entries for value in (entry[0], entry[5], entry[5].split('/')[-1])}
        for entry in load_catalog():
            if entry.name in known or plugins._catalog_installed_dir(entry.name) is not None:
                continue
            version = f' · Hermes {entry.requires_hermes}' if entry.requires_hermes else ''
            yield Capability('Catalog plugin', entry.name, entry.description, entry.category,
                             'Not installed' + version, f'Online details: hermes plugins info -- {quote(entry.name)}',
                             (entry.title,))
        return
    for name, _, description, source, path, key in entries:
        state = plugins._plugin_status(name, enabled, disabled, key, source=source, dir_path=path, active=active)
        label = 'Bundled' if source == 'bundled' else 'Installed'
        activation = 'Enabled by policy · Load status not checked' if state == 'enabled' else state.capitalize()
        yield Capability('Plugin', key, str(description or ''), key, f'{label} · {activation}',
                         f'hermes plugins show -- {quote(key)}', (name,))


def _line(text: str) -> str:
    # Metadata can contain terminal control characters. Render plain, printable text only.
    return ' '.join(''.join(ch if ch.isprintable() else ' ' for ch in text).split())


def show_find(cli, argument):
    from hermes_cli.gateway_tools_notify import gateway_store

    parts = argument.split()
    catalog = '--catalog' in parts
    query = ' '.join(word for word in parts if word != '--catalog')[:300]
    if not _words(query):
        cli._console_print('Usage: /find <task or capability> [--catalog]', markup=False, highlight=False)
        return
    snapshot = False
    if catalog:
        candidates = _plugins(True)
    else:
        store = gateway_store(cli)
        inventory = (store.banner_inventory() or {}) if store is not None else {}
        tool_rows, snapshot = _tools(cli)
        candidates = [*_commands(cli), *_tool_capabilities(tool_rows),
                      *_skills(inventory, tool_rows), *_plugins(False)]
    rows = rank(candidates, query)
    kind = 'Bundled plugin catalog' if catalog else 'Capabilities'
    lines = [f'{kind} · showing {min(len(rows), _LIMIT)} of {len(rows)} matches'] if rows else ['No capabilities matched.']
    if snapshot and not catalog:
        lines.append('Live tool metadata unavailable; showing startup tool names only.')
    for row in rows[:_LIMIT]:
        description = _line(row.description)
        lines += [f'{row.kind}  {_line(row.name)}  [{_line(row.state)}]']
        if description:
            lines.append('  ' + (description if len(description) <= 140 else description[:137] + '...'))
        if row.action:
            lines.append('  → ' + _line(row.action))
    # One output write: otherwise the prompt redraw can split every result line.
    sys.stdout.write('\n'.join(lines) + '\n')
