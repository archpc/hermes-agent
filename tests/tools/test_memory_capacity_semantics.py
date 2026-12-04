"""Capacity semantics: exhaustion refuses, never evicts; external oversize is preserved on load.

The 2026-11-22 migration to the upstream 2200/1375 limits is deliberate. These tests pin the
behaviour that makes that safe: a refused write leaves the store intact, the budget is counted on
delimiter-joined CHARACTERS (not file bytes), and a file grown outside the tool is loaded whole
with a warning rather than silently truncated.
"""

import pytest

from tools.memory_tool_store import ENTRY_DELIMITER, MemoryStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    s = MemoryStore(memory_char_limit=120, user_char_limit=60)
    s.load_from_disk()
    return s


def _disk(tmp_path, name="MEMORY.md"):
    p = tmp_path / name
    return p.read_text() if p.exists() else ""


def test_over_budget_add_is_refused_and_evicts_nothing(store, tmp_path):
    assert store.add("memory", "first rule")["success"] is True
    before = _disk(tmp_path)
    result = store.add("memory", "x" * 200)
    assert result["success"] is False
    assert "would exceed the limit" in result.get("error", "")
    assert result.get("current_entries") == ["first rule"], "the model must see live entries to consolidate"
    assert store._entries_for("memory") == ["first rule"]
    assert _disk(tmp_path) == before, "a refused write must not touch the file"


def test_add_at_exact_limit_is_accepted(store):
    first = "a" * 50
    second = "b" * (120 - (len(first) + len(ENTRY_DELIMITER)))
    assert store.add("memory", first)["success"] is True
    assert store.add("memory", second)["success"] is True
    assert store._char_count("memory") == 120
    assert store.add("memory", "c")["success"] is False


def test_budget_counts_characters_not_bytes(store):
    # 40 em dashes = 40 chars but 120 UTF-8 bytes: a byte-based budget would refuse this.
    entry = "—" * 40
    assert store.add("memory", entry)["success"] is True
    assert store._char_count("memory") == 40


def test_patch_growth_beyond_limit_is_refused_without_change(store):
    assert store.add("memory", "keep this short rule")["success"] is True
    before = list(store._entries_for("memory"))
    result = store.patch("memory", "short", "y" * 300)
    assert result["success"] is False
    assert store._entries_for("memory") == before


def test_oversized_external_file_loads_whole_and_blocks_growth(tmp_path, monkeypatch, caplog):
    (tmp_path / "MEMORY.md").write_text(ENTRY_DELIMITER.join(["m" * 100, "n" * 100]))
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    s = MemoryStore(memory_char_limit=120, user_char_limit=60)
    with caplog.at_level("WARNING"):
        s.load_from_disk()
    assert s._entries_for("memory") == ["m" * 100, "n" * 100], "load must not truncate"
    assert any("exceeds its char limit" in r.getMessage() for r in caplog.records)
    assert s.add("memory", "one more")["success"] is False
    assert s._entries_for("memory") == ["m" * 100, "n" * 100]


def test_remove_frees_capacity_and_is_persisted(store, tmp_path):
    store.add("memory", "alpha rule")
    store.add("memory", "beta rule")
    assert store.remove("memory", "alpha")["success"] is True
    assert store._entries_for("memory") == ["beta rule"]
    reloaded = MemoryStore(memory_char_limit=120, user_char_limit=60)
    reloaded.load_from_disk()
    assert reloaded._entries_for("memory") == ["beta rule"]
