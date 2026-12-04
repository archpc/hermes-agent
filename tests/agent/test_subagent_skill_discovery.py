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
    assert len(prompt) < 300, f"Expected compact stub (<300 chars), got {len(prompt)} chars"
    assert "skills_list" in prompt and "skill_view" in prompt
    assert "when its procedure adds value" in prompt
    assert "<available_skills>" not in prompt
    leaf.valid_tool_names = ["skill_view"]
    view_only = _skills_prompt(leaf)
    assert "skill_view" in view_only and "skills_list" not in view_only
    assert "when its procedure adds value" in view_only


def test_leaf_subagent_without_discovery_tools_gets_empty_skills_prompt(tmp_path, monkeypatch):
    from agent.system_prompt import _skills_prompt

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_fake_skills(tmp_path)
    leaf_no_skills = _make_subagent(valid_tools=["read_file", "terminal"], role="leaf")
    leaf_manage_only = _make_subagent(valid_tools=["read_file", "skill_manage"], role="leaf")

    assert _skills_prompt(leaf_no_skills) == ""
    assert _skills_prompt(leaf_manage_only) == ""


def test_nested_orchestrator_by_delegate_task_tool_retains_full_skills_index(tmp_path, monkeypatch):
    from agent.system_prompt import _skills_prompt

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_fake_skills(tmp_path)
    orch = _make_subagent(
        valid_tools=["read_file", "delegate_task", "skills_list", "skill_view"],
        role="leaf",  # even without _delegation_role='orchestrator', delegate_task presence marks orchestrator
    )
    prompt = _skills_prompt(orch)

    assert "<available_skills>" in prompt
    assert "sample-skill-00" in prompt


def test_cli_agent_retains_full_skills_index(tmp_path, monkeypatch):
    from agent.system_prompt import _skills_prompt

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_fake_skills(tmp_path)
    cli_agent = _make_subagent(valid_tools=["read_file", "skills_list", "skill_view"], role="leaf")
    cli_agent.platform = "cli"
    prompt = _skills_prompt(cli_agent)

    assert "<available_skills>" in prompt
    assert "sample-skill-00" in prompt


def test_leaf_subagent_help_guidance_not_contradictory(tmp_path, monkeypatch):
    from agent.prompt_builder import HERMES_AGENT_HELP_GUIDANCE, HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS
    from agent.system_prompt import build_system_prompt_parts

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    hermes_skill_dir = tmp_path / "skills" / "autonomous-ai-agents" / "hermes-agent"
    hermes_skill_dir.mkdir(parents=True, exist_ok=True)
    (hermes_skill_dir / "SKILL.md").write_text(
        "---\nname: hermes-agent\ndescription: Hermes Agent docs.\n---\n# Hermes Agent\n",
        encoding="utf-8",
    )
    leaf = _make_subagent(valid_tools=["read_file", "skills_list", "skill_view"], role="leaf")
    parts = build_system_prompt_parts(leaf)

    assert HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS in parts["stable"]
    assert HERMES_AGENT_HELP_GUIDANCE not in parts["stable"]
    assert "<available_skills>" not in parts["volatile"]
    assert "skills_list" in parts["volatile"] and "skill_view" in parts["volatile"]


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


def test_parent_selected_skills_go_in_child_task_message_and_fail_soft(tmp_path, monkeypatch):
    from agent.prompt_caching import apply_anthropic_cache_control
    from agent.subagents.progress import _build_child_system_prompt, child_task_message

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed_fake_skills(tmp_path)

    msg_unknown = child_task_message(
        "inspect code",
        "shared context",
        skills=["nonexistent-skill-xyz-99999"],
    )
    msg_plain = child_task_message("inspect code", "shared context")
    assert msg_unknown == "CONTEXT:\nshared context\n\nTASK:\ninspect code"
    assert msg_plain == msg_unknown

    # Real skills load into child_task_message AFTER CONTEXT: and BEFORE TASK:
    brief = "Repo layout and rules: " + "x" * 2000
    msg_s0 = child_task_message("goal one", brief, skills=["sample-skill-00"])
    msg_s1 = child_task_message("goal two", brief, skills=["sample-skill-01"])
    assert msg_s0.startswith(f"CONTEXT:\n{brief}\n\nSKILLS:\n")
    assert "sample-skill-00" in msg_s0 and "Body text." in msg_s0
    assert msg_s0.endswith("\n\nTASK:\ngoal one")
    assert msg_s1.startswith(f"CONTEXT:\n{brief}\n\nSKILLS:\n")
    assert "sample-skill-01" in msg_s1 and "Body text." in msg_s1
    assert msg_s1.endswith("\n\nTASK:\ngoal two")

    # Shared system prompt stays byte-identical regardless of per-task skills
    sys_a = _build_child_system_prompt(workspace_path=None, role="leaf")
    sys_b = _build_child_system_prompt(workspace_path=None, role="leaf")
    assert sys_a == sys_b
    assert "sample-skill-00" not in sys_a and "sample-skill-01" not in sys_b

    # Shared CONTEXT: prefix remains one cacheable prefix for siblings with different skills
    def first_user_parts(content):
        planned = apply_anthropic_cache_control([{"role": "system", "content": sys_a}, {"role": "user", "content": content}])
        return planned[1]["content"]

    parts_s0 = first_user_parts(msg_s0)
    parts_s1 = first_user_parts(msg_s1)
    assert parts_s0[0] == parts_s1[0]
    assert brief in parts_s0[0]["text"]
    assert "cache_control" in parts_s0[0]
    assert parts_s0[1]["text"].endswith("goal one")
    assert parts_s1[1]["text"].endswith("goal two")

    # Skills without context still work cleanly
    msg_no_ctx = child_task_message("solo goal", None, skills=["sample-skill-00"])
    assert msg_no_ctx.startswith("SKILLS:\n") and msg_no_ctx.endswith("\n\nTASK:\nsolo goal")
    assert child_task_message("solo goal", None, skills=["nonexistent-skill-xyz-99999"]) == "solo goal"
