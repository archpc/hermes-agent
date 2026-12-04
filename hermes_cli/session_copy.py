"""``/copy session`` and ``/copy turns``: a transcript-shaped clipboard payload.

Selection and formatting live here; the CLI handler owns the transport. Rendering reuses
``hermes_cli.session_export`` — this module walks turns and filters rows, never serializes.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, replace
from typing import Any

COPY_FORMATS = ("md", "text", "json")
_USAGE_FORMATS = "md|text|json"


class CopyError(ValueError):
    """A user-facing refusal: bad arguments, nothing to copy, or too large to render."""


@dataclass(frozen=True)
class CopyOptions:
    scope: str = "session"  # session | turns
    turn_start: int | None = None
    turn_end: int | None = None
    last_turns: int | None = None
    fmt: str = "md"
    redact: bool = False
    include_tools: bool = True
    roles: frozenset[str] | None = None
    to_file: bool = False
    file_path: str | None = None


@dataclass
class CopyPayload:
    text: str
    fmt: str
    session_id: str
    stats: dict[str, int]


USAGE = f"""/copy session | /copy turns [N | A..B] [options]

  session           the whole transcript, compaction lineage included
  turns [N]         the last N turns (default 1)
  turns A..B        an absolute turn range, 1-based and inclusive

Options:
  --format {_USAGE_FORMATS}   md (session default), text (turns default), json
  --redact                   scrub API keys, tokens and credentials
  --no-tools                 omit tool results and tool-call arguments
  --user-only | --assistant-only
  --file [path]              write the file and copy its path instead of its text"""


# ── argument parsing ──────────────────────────────────────────────────────

def parse_copy_args(arg: str) -> CopyOptions:
    """Parse the tokens after ``/copy``. Raises :class:`CopyError` with usage on anything unclear."""
    try:
        tokens = shlex.split(arg or "")
    except ValueError as exc:
        raise CopyError(f"{exc}\n{USAGE}") from exc
    if not tokens:
        raise CopyError(USAGE)
    scope, rest = tokens[0], tokens[1:]
    if scope == "session":
        opts = CopyOptions(fmt="md")
        return _parse_flags(rest, opts)
    if scope == "turns":
        opts = CopyOptions(scope="turns", fmt="text")
        selector, rest = (rest[0], rest[1:]) if rest and not rest[0].startswith("-") else (None, rest)
        opts = _parse_turn_selector(opts, selector) if selector else replace(opts, last_turns=1)
        return _parse_flags(rest, opts)
    raise CopyError(USAGE)


def _parse_turn_selector(opts: CopyOptions, selector: str) -> CopyOptions:
    if ".." in selector:
        parts = selector.split("..")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            raise CopyError(USAGE)
        start, end = (int(part) for part in parts)
        if start < 1 or end < start:
            raise CopyError(USAGE)
        return replace(opts, turn_start=start, turn_end=end)
    if not selector.isdigit() or int(selector) < 1:
        raise CopyError(USAGE)
    return replace(opts, last_turns=int(selector))


def _parse_flags(tokens: list[str], opts: CopyOptions) -> CopyOptions:
    role_flag: str | None = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in ("--format", "-f"):
            value = tokens[index + 1] if index + 1 < len(tokens) else ""
            if value not in COPY_FORMATS:
                raise CopyError(f"--format expects {_USAGE_FORMATS}\n{USAGE}")
            opts, index = replace(opts, fmt=value), index + 2
        elif token == "--redact":
            opts, index = replace(opts, redact=True), index + 1
        elif token == "--no-tools":
            opts, index = replace(opts, include_tools=False), index + 1
        elif token in ("--user-only", "--assistant-only"):
            role = token[2:-5]
            if role_flag and role_flag != role:
                raise CopyError(USAGE)
            role_flag = role
            opts, index = replace(opts, roles=frozenset({role})), index + 1
        elif token == "--file":
            following = tokens[index + 1] if index + 1 < len(tokens) else ""
            if following and not following.startswith("-"):
                opts, index = replace(opts, to_file=True, file_path=following), index + 2
            else:
                opts, index = replace(opts, to_file=True), index + 1
        elif token in ("--help", "-h"):
            raise CopyError(USAGE)
        else:
            raise CopyError(f"Unknown option {token!r}\n{USAGE}")
    return opts


# ── selection + rendering ────────────────────────────────────────────────

def render_copy(db: Any, session_id: str, opts: CopyOptions, *, history: list | None = None) -> CopyPayload:
    """Select rows for *opts* and render them. Reads storage unless *history* is given and no row exists."""
    lineage, messages, session = _load(db, session_id, history)
    if not messages:
        raise CopyError("This session has no stored messages to copy.")
    turns = _turns(messages)
    selected, turn_count = _select(messages, turns, opts)
    selected, filtered = _filter(selected, opts)
    if not selected:
        raise CopyError("Nothing left to copy after the filters.")
    if opts.redact:
        from hermes_cli.session_export_md import redact_session_data

        selected = redact_session_data({"messages": selected})["messages"]
    stats = {
        "messages": len(selected),
        "turns": turn_count,
        "total_turns": len(turns),
        "segments": len(lineage),
        "compacted": sum(1 for message in selected if message.get("compacted")),
        "filtered": filtered,
    }
    data = {**(session or {"id": session_id}), "messages": selected,
            "message_count": len(selected), "lineage_session_ids": lineage}
    return CopyPayload(text=_render(session_id, data, opts, stats), fmt=opts.fmt, session_id=session_id, stats=stats)


def _load(db: Any, session_id: str, history: list | None) -> tuple[list[str], list[dict], dict | None]:
    """(lineage ids, display rows, session metadata). Storage first; *history* only when it has no row."""
    if db is not None:
        session = db.get_session(session_id) or None
        if session:
            lineage = db.get_compression_lineage(session_id) or [session_id]
            _check_export_budget(db, lineage)
            messages = db.get_messages(session_id, include_compacted=True, include_ancestors=True)
            return lineage, messages, session
    if history:
        return [session_id], [message for message in history if isinstance(message, dict)], None
    return [session_id], [], None


def _check_export_budget(db: Any, lineage: list[str]) -> None:
    """Refuse an oversized render instead of risking the whole store in memory (same knob as /save json)."""
    from hermes_state import SessionExportTooLargeError, resolved_max_export_messages

    limit = resolved_max_export_messages()
    if not limit:
        return
    try:
        db.assert_exports_safe(lineage, max_messages=limit)
    except SessionExportTooLargeError as exc:
        raise CopyError(f"{exc}\nRaise sessions.max_export_messages or set it to 0 to disable the guard.") from exc


def _turns(messages: list[dict]) -> list[list[dict]]:
    """Split display rows into turns: a user row anchors one, its followers belong to it. Rows before
    the first user row lead into turn 1, so they are never silently dropped when turn 1 is selected."""
    turns: list[list[dict]] = []
    for message in messages:
        is_user = message.get("role") == "user"
        if not turns:
            turns.append([message])
        elif is_user and any(row.get("role") == "user" for row in turns[-1]):
            turns.append([message])  # a user row opens the next turn
        else:
            turns[-1].append(message)  # a follower, or the first user row after leading rows
    return turns


def _select(messages: list[dict], turns: list[list[dict]], opts: CopyOptions) -> tuple[list[dict], int]:
    if opts.scope == "session":
        return list(messages), len(turns)
    if not turns or not any(message.get("role") == "user" for message in messages):
        raise CopyError("This session has no user turns to copy.")
    total = len(turns)
    if opts.last_turns is not None:
        if opts.last_turns > total:
            raise CopyError(f"This session has {total} turn(s); asked for the last {opts.last_turns}.")
        start, end = total - opts.last_turns + 1, total
    else:
        start, end = opts.turn_start or 1, opts.turn_end or total
        if start < 1 or end > total or end < start:
            raise CopyError(f"Turn range {start}..{end} is outside this session's 1..{total}.")
    return [message for chunk in turns[start - 1:end] for message in chunk], end - start + 1


def _filter(messages: list[dict], opts: CopyOptions) -> tuple[list[dict], int]:
    kept: list[dict] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        if opts.roles is not None and role not in opts.roles:
            continue
        if not opts.include_tools:
            if role == "tool":
                continue
            if message.get("tool_calls"):
                message = {key: value for key, value in message.items() if key != "tool_calls"}
        kept.append(message)
    return kept, len(messages) - len(kept)


def _render(session_id: str, data: dict, opts: CopyOptions, stats: dict) -> str:
    if opts.fmt == "json":
        return json.dumps(_json_shape(session_id, data, opts, stats), indent=2, ensure_ascii=False, default=str)
    from hermes_cli.session_export import render_sessions_export

    return render_sessions_export([data], fmt="markdown" if opts.fmt == "md" else "text")


def _json_shape(session_id: str, data: dict, opts: CopyOptions, stats: dict) -> dict:
    """The selected rows as stored, plus what the selection was: the same set md/text render."""
    session = {key: data.get(key) for key in
               ("id", "title", "model", "source", "started_at", "lineage_session_ids")}
    return {
        "session": {**session, "id": data.get("id") or session_id},
        "copy": {
            "version": 1,
            "scope": opts.scope,
            "turn_start": opts.turn_start,
            "turn_end": opts.turn_end,
            "last_turns": opts.last_turns,
            "include_tools": opts.include_tools,
            "roles": sorted(opts.roles) if opts.roles else None,
            "redacted": opts.redact,
            "messages": stats["messages"],
            "turns": stats["turns"],
            "total_turns": stats["total_turns"],
            "compacted": stats["compacted"],
            "filtered": stats["filtered"],
        },
        "messages": data["messages"],
    }
