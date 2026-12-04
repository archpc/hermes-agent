"""Assemble the "learning made visible" graph for desktop.

Scoped to what a user actually learns over time: non-base, learned/profile
skills (agent-created or used) plus ``MEMORY.md`` / ``USER.md`` chunks as
first-class nodes. Skill links come from declared ``related_skills``;
memory→skill links are derived from lexical overlap.

Semantic boundaries:
- **Acquisition**: when a skill was created/learned (or first observed).
- **Retrieval**: raw ``skill_view`` tool loads in ``state.db`` (``retrievalCount``).
- **Reuse**: deduplicated ``(skill, session)`` pairs in top-level ``state.db``
  sessions (``reuseSessions``), ordered chronologically by first load per session.
- **Graph links**: ``related_skills`` and lexical memory↔skill edges are
  visualization metadata only; they are not used during skill retrieval.

Why efficiency/reliability attribution remains unsupported:
  Session-level ``state.db`` metrics (``estimated_cost_usd``, token counts,
  ``api_call_count``, tool errors) cannot be causally attributed to skill reuse:
  (1) multi-skill sessions share one session-level total across every skill
  loaded, (2) reuse cohorts shift toward newer/more expensive models and higher
  prompt-cache hit rates, and (3) within-model stratified analysis showed flat
  API calls, active time, and error rates across repeated uses.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Optional

from agent.skill_utils import EXCLUDED_SKILL_DIRS
from hermes_constants import get_hermes_home

_USAGE_TS_KEYS = ("last_activity_at", "last_used_at", "last_viewed_at", "last_patched_at", "created_at")


@dataclass
class SkillNode:
    name: str
    category: str
    source: str = "profile"
    timestamp: Optional[int] = None
    use_count: int = 0
    state: str = "active"
    created_by: Optional[str] = None
    pinned: bool = False
    related: list[str] = field(default_factory=list)


def _fm_field(fm: dict[str, Any], key: str) -> Any:
    """Top-level ``key`` or ``metadata.hermes.<key>``; tolerant of the string-valued
    frontmatter that ``parse_frontmatter``'s malformed-YAML fallback produces."""
    if fm.get(key):
        return fm[key]
    meta = fm.get("metadata")
    hermes = meta.get("hermes") if isinstance(meta, dict) else None
    return hermes.get(key) if isinstance(hermes, dict) else None


def _related(fm: dict[str, Any]) -> list[str]:
    raw = _fm_field(fm, "related_skills")
    raw = raw.strip("[]").split(",") if isinstance(raw, str) else raw
    return [str(r).strip() for r in raw if str(r).strip()] if isinstance(raw, list) else []


def _load_usage() -> dict[str, dict[str, Any]]:
    try:
        from tools.skill_usage import load_usage
        return load_usage()
    except Exception:
        try:
            return json.loads((get_hermes_home() / "skills" / ".usage.json").read_text(encoding="utf-8-sig"))
        except Exception:
            return {}


def _to_int_ts(value: Any) -> Optional[int]:
    """Epoch seconds from a number, numeric string, or ISO timestamp; None otherwise."""
    try:
        if value is None or not (s := str(value).strip()):
            return None
        if isinstance(value, (int, float)):
            return int(value)
        try:
            return int(float(s))
        except ValueError:
            parsed = datetime.fromisoformat(s)
            return int((parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)).timestamp())
    except Exception:
        return None


def build_skill_nodes(skill_roots: list[tuple[str, Path]]) -> dict[str, SkillNode]:
    usage = _load_usage()
    nodes: dict[str, SkillNode] = {}
    # Tag skills mounted from skills.external_dirs so the journey graph can keep them out of
    # learning milestones (#108032): a mount is configured, not learned. Path-based (the common
    # symlink into the profile tree resolves to the external root), so a local copy of the same
    # name still classifies as its own source.
    try:
        from agent.skill_utils import is_external_skill_path
    except Exception:
        is_external_skill_path = None  # type: ignore[assignment]
    for source, root in skill_roots:
        for skill_md in root.rglob("SKILL.md") if root.exists() else ():
            if EXCLUDED_SKILL_DIRS.intersection(skill_md.relative_to(root).parts):
                continue
            try:
                text = skill_md.read_text(encoding="utf-8-sig")[:4000]
            except OSError:
                continue
            try:
                from agent.skill_utils import parse_frontmatter
                fm = parse_frontmatter(text)[0] or {}
            except Exception:
                fm = {}
            name = str(fm.get("name") or skill_md.parent.name).strip()
            if not name or name in nodes:
                continue
            rec, cat, parts = usage.get(name, {}), _fm_field(fm, "category"), skill_md.parts  # …/skills/<category>/<skill>/SKILL.md
            usage_ts = next((ts for ts in (_to_int_ts(rec.get(k)) for k in _USAGE_TS_KEYS) if ts is not None), None)
            # Local variable: never overwrite `source` — the loop variable must keep its
            # per-root value for the NEXT skill in the same root, or every skill yielded
            # after the first external mount inherits "external" (ext4 hash order can
            # interleave a symlinked mount before a local skill in one root).
            node_source = "external" if (is_external_skill_path is not None and is_external_skill_path(skill_md)) else source
            nodes[name] = SkillNode(
                name=name, category=str(cat) if cat else parts[-3] if len(parts) >= 3 else "general", source=node_source,
                timestamp=usage_ts or _to_int_ts(skill_md.stat().st_mtime),
                use_count=int(rec.get("use_count", 0) or 0), state=str(rec.get("state", "active") or "active"),
                created_by=rec.get("created_by"), pinned=bool(rec.get("pinned", False)), related=_related(fm),
            )
    return nodes


def build_edges(nodes: dict[str, SkillNode]) -> list[tuple[str, str]]:
    """Undirected related_skills edges where BOTH endpoints exist (deduped, first-seen order)."""
    return list(dict.fromkeys(
        (min(node.name, target), max(node.name, target)) for node in nodes.values() for target in node.related if target in nodes and target != node.name
    ))


def density_stats(nodes: dict[str, SkillNode], edges: list[tuple[str, str]]) -> dict[str, Any]:
    linked, cats, n = {x for edge in edges for x in edge}, Counter(x.category for x in nodes.values()), len(nodes) or 1
    return {
        "nodes": len(nodes), "related_edges": len(edges), "edges_per_node": round(len(edges) / n, 3),
        "linked_nodes": len(linked), "isolated_pct": round(100 * (n - len(linked)) / n, 1), "categories": len(cats),
        "agent_created": sum(1 for x in nodes.values() if x.created_by == "agent"),
        "used": sum(1 for x in nodes.values() if x.use_count > 0),
        "top_categories": sorted(cats.items(), key=lambda kv: -kv[1])[:8],
    }


def memory_fingerprint(entry: str) -> str:
    """Short stable digest of a memory entry's TEXT, carried in the node id.

    A journey card is identified by what it says, not by where it sat: an earlier entry can be
    removed (an agent ``memory_tool`` remove mid-turn, a Journey delete without a refetch)
    between the graph being drawn and the user submitting an edit, and a bare index then names
    somebody else's card (#119668).
    Cards and the mutation path both read entries through ``MemoryStore._read_file``, so the
    same entry digests the same on both sides (a BOM'd file included).
    """
    return hashlib.sha256(entry.strip().encode("utf-8")).hexdigest()[:12]


def memory_node_id(card: dict[str, Any], index: int) -> str:
    """``memory:<source>:<index>:<fingerprint>`` — position for the occurrence, text for identity."""
    return f"memory:{card['source']}:{index}:{card['fingerprint']}"


def _memory_cards() -> list[dict[str, Any]]:
    """``MEMORY.md`` / ``USER.md`` entries as the memory tool parses them; every
    entry becomes one card (MEMORY.md cards first, then USER.md)."""
    from tools.memory_tool import MemoryStore

    base = get_hermes_home() / "memories"
    cards: list[dict[str, Any]] = []
    for fname, source in (("MEMORY.md", "memory"), ("USER.md", "profile")):
        path = base / fname
        try:
            file_ts = _to_int_ts(path.stat().st_mtime)
        except OSError:
            continue
        # The store's own parser (utf-8-sig, same delimiter): a hand-rolled split kept a Notepad
        # BOM glued to the first entry, so its fingerprint never matched the store's and the card
        # was "stale" forever.
        for chunk_idx, chunk in enumerate(MemoryStore._read_file(path)):
            first = chunk.splitlines()[0].strip().lstrip("# ").strip()
            cards.append({
                "source": source, "timestamp": file_ts + chunk_idx if file_ts is not None else None,
                "title": (first[:80] + "…") if len(first) > 80 else first, "body": chunk[:1200],
                # Digest the WHOLE chunk, not the truncated ``body`` a long memory renders with.
                "fingerprint": memory_fingerprint(chunk),
            })
    return cards


def _tokenize(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) >= 3}


def _memory_skill_edges(memory_cards: list[dict[str, Any]], skills: list[SkillNode]) -> list[tuple[str, str]]:
    """Top-4 lexically overlapping skills per memory card (name hit weighs 6)."""
    edges: list[tuple[str, str]] = []
    skill_meta = [(s.name, _tokenize(s.name), s.name.lower()) for s in skills]
    for idx, card in enumerate(memory_cards):
        text = f"{card.get('title', '')}\n{card.get('body', '')}".lower()
        text_tokens = _tokenize(text)
        scored = sorted(
            ((score, name) for name, tokens, name_lower in skill_meta if (score := (6 if name_lower in text else 0) + len(tokens & text_tokens)) > 0),
            key=lambda x: (-x[0], x[1]),
        )
        edges.extend((memory_node_id(card, idx), name) for _, name in scored[:4])
    return edges


def _has_learning_signal(node: SkillNode) -> bool:
    """Graph-worthy: agent-created, user-taught (/learn), or actually used.

    ``created_by="learn"`` is a learning-signal marker only — curator management stays keyed
    strictly on ``"agent"`` (see ``tools.skill_usage._is_curator_managed_record``). External
    mounts are never a learning milestone: they were configured by the user, not learned, so
    even a used external skill stays out of the journey graph (#108032).
    """
    return node.source != "external" and (node.created_by in {"agent", "learn"} or node.use_count > 0)


_ATTRIBUTION_NOTE = (
    "Efficiency and reliability attribution is not shown: state.db records cost, "
    "tokens, and errors per session rather than per skill window, and within-model "
    "reuse curves are flat once model-mix and prompt-cache shifts are controlled."
)


def _parse_skill_view_name(content: Any) -> Optional[str]:
    if not isinstance(content, str):
        return None
    s = content.lstrip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(obj, dict) or obj.get("success") is not True:
        return None
    name = obj.get("name")
    return str(name).strip() if name else None


def load_reuse_telemetry(
    allowed_skills: Optional[set[str]] = None,
    *,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Read-only skill retrieval and session-deduplicated reuse telemetry from ``state.db``.

    Never creates or mutates ``state.db`` and performs no background polling.
    """
    empty: dict[str, Any] = {
        "per_skill": {},
        "total_retrievals": 0,
        "total_session_uses": 0,
        "reused_skills": 0,
        "one_off_skills": 0,
        "buckets": [],
        "attribution_note": _ATTRIBUTION_NOTE,
    }
    path = db_path or (get_hermes_home() / "state.db")
    if not path.exists():
        return empty

    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=0.5)
    except sqlite3.Error:
        return empty

    try:
        has_tables = {
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                "AND name IN ('messages', 'sessions', 'messages_fts', 'state_meta')"
            )
        }
        if not {"messages", "sessions"}.issubset(has_tables):
            return empty

        use_fts = "messages_fts" in has_tables
        if use_fts and "state_meta" in has_tables:
            rebuilding = con.execute(
                "SELECT 1 FROM state_meta WHERE key = 'fts_rebuild_high_water' LIMIT 1"
            ).fetchone()
            if rebuilding is not None:
                use_fts = False

        if use_fts:
            sql = """
                SELECT m.session_id, m.timestamp, m.content
                FROM messages m
                JOIN sessions s ON s.id = m.session_id
                WHERE m.id IN (SELECT rowid FROM messages_fts WHERE tool_name MATCH 'skill_view')
                  AND m.role = 'tool' AND m.tool_name = 'skill_view'
                  AND s.source != 'subagent'
            """
        else:
            sql = """
                SELECT m.session_id, m.timestamp, m.content
                FROM messages m
                JOIN sessions s ON s.id = m.session_id
                WHERE m.role = 'tool' AND m.tool_name = 'skill_view'
                  AND s.source != 'subagent'
            """

        retrievals_by_skill: Counter[str] = Counter()
        retrieval_day_counts: Counter[str] = Counter()
        first_in_session: dict[tuple[str, str], int] = {}

        for session_id, raw_ts, content in con.execute(sql):
            name = _parse_skill_view_name(content)
            if not name or (allowed_skills is not None and name not in allowed_skills):
                continue
            ts = _to_int_ts(raw_ts)
            if ts is None:
                continue
            retrievals_by_skill[name] += 1
            day = datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")
            retrieval_day_counts[day] += 1
            key = (name, str(session_id))
            if key not in first_in_session or ts < first_in_session[key]:
                first_in_session[key] = ts
    except sqlite3.Error:
        return empty
    finally:
        con.close()

    session_ts_by_skill: dict[str, list[int]] = defaultdict(list)
    day_sessions: dict[str, set[tuple[str, str]]] = defaultdict(set)
    day_skills: dict[str, set[str]] = defaultdict(set)
    day_min_ts: dict[str, int] = {}

    for (name, session_id), ts in first_in_session.items():
        session_ts_by_skill[name].append(ts)
        day = datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")
        day_sessions[day].add((name, session_id))
        day_skills[day].add(name)
        if day not in day_min_ts or ts < day_min_ts[day]:
            day_min_ts[day] = ts

    per_skill: dict[str, dict[str, Any]] = {}
    for name, r_count in retrievals_by_skill.items():
        tss = sorted(session_ts_by_skill.get(name, ()))
        per_skill[name] = {
            "retrievals": r_count,
            "reuse_sessions": len(tss),
            "first_reuse_at": tss[0] if tss else None,
            "last_reuse_at": tss[-1] if tss else None,
        }

    buckets = [
        {
            "date": day,
            "ts": day_min_ts[day],
            "session_uses": len(day_sessions[day]),
            "retrievals": retrieval_day_counts[day],
            "skills": len(day_skills[day]),
        }
        for day in sorted(day_sessions)
    ]
    reused_skills = sum(1 for v in per_skill.values() if v["reuse_sessions"] >= 2)
    one_off_skills = sum(1 for v in per_skill.values() if v["reuse_sessions"] == 1)
    return {
        "per_skill": per_skill,
        "total_retrievals": sum(retrievals_by_skill.values()),
        "total_session_uses": len(first_in_session),
        "reused_skills": reused_skills,
        "one_off_skills": one_off_skills,
        "buckets": buckets,
        "attribution_note": _ATTRIBUTION_NOTE,
    }


def build_learning_graph() -> dict[str, Any]:
    """Full payload for the desktop learning panel: non-base skills with real
    learning signal (agent-created or used) plus memory chunks as graph nodes."""
    from hermes_cli._startup_fast import project_root_str
    roots = [("base", Path(project_root_str()) / "skills"), ("profile", get_hermes_home() / "skills")]
    learned_skills = {
        name: node for name, node in build_skill_nodes(roots).items()
        if node.source != "base" and _has_learning_signal(node)
    }
    skill_edges, memory_cards = build_edges(learned_skills), _memory_cards()
    memory_edges = _memory_skill_edges(memory_cards, list(learned_skills.values()))
    reuse = load_reuse_telemetry(set(learned_skills))
    per_skill_reuse = reuse["per_skill"]
    clusters = Counter(node.category for node in learned_skills.values())
    if memory_cards:
        clusters["memory"] = len(memory_cards)

    graph_nodes = [
        {
            "id": n.name, "label": n.name, "kind": "skill", "timestamp": n.timestamp, "category": n.category,
            "useCount": n.use_count, "state": n.state, "createdBy": n.created_by, "pinned": n.pinned,
            "retrievalCount": per_skill_reuse.get(n.name, {}).get("retrievals", 0),
            "reuseSessions": per_skill_reuse.get(n.name, {}).get("reuse_sessions", 0),
            "firstReuseAt": per_skill_reuse.get(n.name, {}).get("first_reuse_at"),
            "lastReuseAt": per_skill_reuse.get(n.name, {}).get("last_reuse_at"),
        }
        for n in learned_skills.values()
    ] + [
        {
            "id": memory_node_id(card, i), "label": card["title"], "kind": "memory",
            "memorySource": card["source"], "timestamp": card.get("timestamp"), "category": "memory",
            "useCount": 0, "state": "active", "createdBy": "memory", "pinned": False,
        }
        for i, card in enumerate(memory_cards)
    ]
    return {
        "nodes": graph_nodes,
        "edges": [{"source": a, "target": b} for a, b in skill_edges + memory_edges],
        "clusters": [{"category": c, "count": n} for c, n in sorted(clusters.items(), key=lambda kv: -kv[1])],
        "memory": memory_cards,
        "reuse": {k: v for k, v in reuse.items() if k != "per_skill"},
        "stats": {
            **density_stats(learned_skills, skill_edges),
            "memory_nodes": len(memory_cards), "memory_skill_edges": len(memory_edges), "learned_skills": len(learned_skills),
            "total_retrievals": reuse["total_retrievals"],
            "total_session_uses": reuse["total_session_uses"],
            "reused_skills": reuse["reused_skills"],
            "one_off_skills": reuse["one_off_skills"],
        },
    }
