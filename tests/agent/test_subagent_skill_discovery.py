"""Regression fixtures for selective leaf-worker skill discovery (WS2).

Established before implementation to verify:
1. Leaf subagents receive a compact discovery stub (<500 chars) instead of the full skills index.
2. Nested orchestrators (role='orchestrator' / delegate_task capable) retain full skill index visibility.
3. delegate_task schema accepts optional per-task skills=[...], delivered in child_task_message()
   rather than the shared child system prompt so sibling cache prefixes remain byte-identical.
4. Unknown skill names fail soft without crashing delegation.
"""

from __future__ import annotations

from types import SimpleNamespace


def _make_subagent(*, valid_tools: list[str], role: str = "leaf"):
    return SimpleNamespace(
        load_soul_identity=False,
        platform="subagent",
        model="google/gemini-4-hydrogen",
        provider="nous",
        base_url="https://inference-api.nousresearch.com/v1",
        valid_tool_names=valid_tools,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=None,
        disabled_toolsets=set(),
        ephemeral_system_prompt=None,
        _task_completion_guidance=True,
        _tool_use_enforcement=True,
        _environment_probe=True,
        _kanban_worker_guidance="",
        _memory_store=None,
        _memory_manager=None,
        _skills_snapshot=None,
        _context_cwd_is_launch_artifact=False,
        _session_started_at="Thursday, November 26, 2026 (EST, UTC-05:00)",
        _delegation_role=role,
        pass_session_id=False,
        session_id="",
        _emit_status=lambda *_a, **_k: None,
        context_length=1_000_000,
    )


def _seed_fake_skills(tmp_path):
    skills_dir = tmp_path / "skills" / "testing"
    skills_dir.mkdir(parents=True, exist_ok=True)
    for i in range(15):
        sdir = skills_dir / f"sample-skill-{i:02d}"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "SKILL.md").write_text(
            f"---\nname: sample-skill-{i:02d}\ndescription: Sample skill {i} for regression testing.\n---\n# Skill {i}\nBody text.\n",
            encoding="utf-8",
        )


def test_leaf_subagent_receives_compact_skill_discovery_stub(tmp_path, monkeypatch):
    from agent.system_prompt import _skills_prompt

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_fake_skills(tmp_path)
    leaf = _make_subagent(valid_tools=["read_file", "skills_list", "skill_view"], role="leaf")
    prompt = _skills_prompt(leaf)

    assert prompt, "Leaf subagent with skill tools should still get a compact discovery stub"
    assert len(prompt) < 500, f"Expected compact stub (<500 chars), got {len(prompt)} chars"
    assert "skills_list" in prompt and "skill_view" in prompt
    assert "<available_skills>" not in prompt


def test_nested_orchestrator_retains_full_skills_index(tmp_path, monkeypatch):
    from agent.system_prompt import _skills_prompt

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_fake_skills(tmp_path)
    orch = _make_subagent(
        valid_tools=["read_file", "delegate_task", "skills_list", "skill_view"],
        role="orchestrator",
    )
    prompt = _skills_prompt(orch)

    # Orchestrator retains full index visibility
    assert "skill_view" in prompt
    assert "<available_skills>" in prompt
    assert "sample-skill-00" in prompt


def test_delegate_task_schema_accepts_optional_skills_list():
    from tools.delegate_task_tool import DELEGATE_TASK_SCHEMA

    task_props = DELEGATE_TASK_SCHEMA["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert "skills" in task_props
    assert task_props["skills"]["type"] == "array"
    assert task_props["skills"]["items"]["type"] == "string"


def test_parent_selected_skills_go_in_child_task_message_and_fail_soft():
    from agent.subagents.progress import child_task_message

    msg_with_skills = child_task_message(
        "inspect code",
        "shared context",
        skills=["nonexistent-skill-xyz-99999"],
    )
    msg_plain = child_task_message("inspect code", "shared context")

    assert "TASK:\ninspect code" in msg_with_skills
    assert "shared context" in msg_with_skills
    assert "TASK:\ninspect code" in msg_plain
