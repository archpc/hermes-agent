"""Behavior contracts for the learning-graph assembler.

Asserts invariants (edges resolve to real nodes, clusters cover every node,
memory cards are represented consistently), never a snapshot of the live skill
catalog — that catalog grows every release and a count assertion would be a
change-detector.
"""

from __future__ import annotations

from agent import learning_graph
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def _node(name: str, category: str, related=None):
    n = learning_graph.SkillNode(name=name, category=category)
    n.related = list(related or [])
    return n




def test_density_stats_count_isolated_nodes():
    nodes = {
        "a": _node("a", "x", related=["b"]),
        "b": _node("b", "x", related=["a"]),
        "c": _node("c", "y"),
    }
    stats = learning_graph.density_stats(nodes, learning_graph.build_edges(nodes))

    assert stats["nodes"] == 3
    assert stats["linked_nodes"] == 2
    assert stats["isolated_pct"] == round(100 / 3, 1)




def test_memory_is_cards_split_on_separator(tmp_path):
    home = tmp_path / ".hermes"
    (home / "memories").mkdir(parents=True)
    (home / "memories" / "MEMORY.md").write_text(
        "Project uses pytest with xdist\n§\nUser prefers concise responses",
        encoding="utf-8",
    )
    token = set_hermes_home_override(home)
    try:
        graph = learning_graph.build_learning_graph()
    finally:
        reset_hermes_home_override(token)

    titles = [c["title"] for c in graph["memory"]]
    assert "Project uses pytest with xdist" in titles
    assert "User prefers concise responses" in titles
    # Memory cards remain typed cards and also appear as memory-kind nodes.
    assert all(c["source"] in {"memory", "profile"} for c in graph["memory"])
    assert all("timestamp" in c for c in graph["memory"])
    assert any(n["kind"] == "memory" for n in graph["nodes"])






def test_full_payload_shape_and_edge_integrity(tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    token = set_hermes_home_override(home)
    try:
        graph = learning_graph.build_learning_graph()
    finally:
        reset_hermes_home_override(token)

    ids = {n["id"] for n in graph["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in graph["edges"])
    # Every node's category appears in the cluster list.
    cluster_cats = {c["category"] for c in graph["clusters"]}
    assert all(n["category"] in cluster_cats for n in graph["nodes"])
    skill_nodes = [n for n in graph["nodes"] if n["kind"] == "skill"]
    assert graph["stats"]["nodes"] == len(skill_nodes)
    assert graph["stats"]["memory_nodes"] == len(graph["memory"])
    assert all("timestamp" in n for n in graph["nodes"])


def test_build_skill_nodes_skips_profile_install_swap_leftover(tmp_path):
    """A locked old tree a force install left in ``.hermes-dist`` is not a second copy."""
    from agent.skill_utils import DIST_SWAP_DIR

    skills = tmp_path / "skills"
    for skill_dir, body in ((skills / "demo", "new"), (skills / DIST_SWAP_DIR / "demo.old-1", "old")):
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(f"---\nname: demo-{body}\n---\n", encoding="utf-8")

    assert set(learning_graph.build_skill_nodes([("profile", skills)])) == {"demo-new"}


def test_foreground_created_skill_is_in_journey_before_first_use(tmp_path):
    """A skill created in the foreground (/learn, skill_manage) shows in the journey with zero
    uses, while an unmarked never-used local skill (hand-written) stays out."""
    from tools import skill_usage

    home = tmp_path / ".hermes"
    for name in ("fresh-learn-skill", "hand-written"):
        (home / "skills" / "demo" / name).mkdir(parents=True)
        (home / "skills" / "demo" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d.\n---\n\n# {name}\n", encoding="utf-8")
    token = set_hermes_home_override(home)
    try:
        skill_usage.record_created("fresh-learn-skill", agent_created=False)
        skill_nodes = {n["id"] for n in learning_graph.build_learning_graph()["nodes"] if n["kind"] == "skill"}
    finally:
        reset_hermes_home_override(token)

    assert "fresh-learn-skill" in skill_nodes
    assert "hand-written" not in skill_nodes


def test_reuse_telemetry_deduplicates_sessions_and_separates_acquisition_retrieval_reuse(tmp_path):
    """Multiple skill_view calls in one session count as multiple retrievals but 1 session reuse;
    subagents and failed skill_view calls are excluded; newly acquired skills with 0 loads remain
    in the graph with zero retrieval/reuse counts."""
    import json
    import sqlite3
    from tools import skill_usage

    home = tmp_path / ".hermes"
    for name in ("alpha-skill", "beta-skill", "fresh-skill"):
        (home / "skills" / "demo" / name).mkdir(parents=True)
        (home / "skills" / "demo" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d.\n---\n\n# {name}\n", encoding="utf-8"
        )

    db_path = home / "state.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL)")
    con.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, "
        "role TEXT NOT NULL, tool_name TEXT, tool_calls TEXT, content TEXT, timestamp REAL NOT NULL)"
    )
    con.executemany(
        "INSERT INTO sessions (id, source) VALUES (?, ?)",
        [("s1", "cli"), ("s2", "cli"), ("s_sub", "subagent")],
    )
    rows = [
        # alpha-skill loaded twice in s1 (2 retrievals, 1 session) and once in s2 (2nd session)
        ("s1", "tool", "skill_view", json.dumps({"success": True, "name": "alpha-skill"}), 1_700_000_100),
        ("s1", "tool", "skill_view", json.dumps({"success": True, "name": "alpha-skill"}), 1_700_000_200),
        ("s2", "tool", "skill_view", json.dumps({"success": True, "name": "alpha-skill"}), 1_700_086_400),
        # beta-skill loaded once in s1 (1-off) + failed load + subagent load (both excluded)
        ("s1", "tool", "skill_view", json.dumps({"success": True, "name": "beta-skill"}), 1_700_000_300),
        ("s2", "tool", "skill_view", json.dumps({"success": False, "error": "missing"}), 1_700_086_500),
        ("s_sub", "tool", "skill_view", json.dumps({"success": True, "name": "beta-skill"}), 1_700_086_600),
    ]
    con.executemany(
        "INSERT INTO messages (session_id, role, tool_name, content, timestamp) VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    con.commit()
    con.close()

    token = set_hermes_home_override(home)
    try:
        for name in ("alpha-skill", "beta-skill", "fresh-skill"):
            skill_usage.record_created(name, agent_created=True)
        graph = learning_graph.build_learning_graph()
    finally:
        reset_hermes_home_override(token)

    by_id = {n["id"]: n for n in graph["nodes"] if n["kind"] == "skill"}
    assert by_id["alpha-skill"]["retrievalCount"] == 3
    assert by_id["alpha-skill"]["reuseSessions"] == 2
    assert by_id["alpha-skill"]["firstReuseAt"] == 1_700_000_100
    assert by_id["alpha-skill"]["lastReuseAt"] == 1_700_086_400

    assert by_id["beta-skill"]["retrievalCount"] == 1
    assert by_id["beta-skill"]["reuseSessions"] == 1

    assert by_id["fresh-skill"]["retrievalCount"] == 0
    assert by_id["fresh-skill"]["reuseSessions"] == 0

    reuse = graph["reuse"]
    assert reuse["total_retrievals"] == 4
    assert reuse["total_session_uses"] == 3
    assert reuse["reused_skills"] == 1
    assert reuse["one_off_skills"] == 1
    assert len(reuse["buckets"]) == 2
    assert "state.db" in reuse["attribution_note"]


def test_reuse_telemetry_fts_and_full_scan_parity(tmp_path):
    """FTS5 index path and full-table fallback return identical reuse telemetry,
    and an active fts_rebuild_high_water falls back to full scan."""
    import json
    import sqlite3

    db_path = tmp_path / "state.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL)")
    con.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, "
        "role TEXT NOT NULL, tool_name TEXT, tool_calls TEXT, content TEXT, timestamp REAL NOT NULL)"
    )
    con.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute(
        "CREATE VIRTUAL TABLE messages_fts USING fts5(content, tool_name, tool_calls, content='messages', content_rowid='id')"
    )
    con.execute("INSERT INTO sessions (id, source) VALUES ('s1', 'cli'), ('s2', 'cli')")
    rows = [
        ("s1", "tool", "skill_view", json.dumps({"success": True, "name": "alpha-skill"}), 1_700_000_100),
        ("s2", "tool", "skill_view", json.dumps({"success": True, "name": "alpha-skill"}), 1_700_086_400),
        ("s1", "tool", "terminal", json.dumps({"exit_code": 0}), 1_700_000_150),
    ]
    con.executemany(
        "INSERT INTO messages (session_id, role, tool_name, content, timestamp) VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    con.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    con.commit()

    fts_res = learning_graph.load_reuse_telemetry({"alpha-skill"}, db_path=db_path)
    # Simulate active FTS rebuild -> forces full-scan fallback
    con.execute("INSERT INTO state_meta (key, value) VALUES ('fts_rebuild_high_water', '999')")
    con.commit()
    con.close()

    full_res = learning_graph.load_reuse_telemetry({"alpha-skill"}, db_path=db_path)
    assert fts_res == full_res
    assert fts_res["total_retrievals"] == 2
    assert fts_res["total_session_uses"] == 2
