"""Regression suite for the smaller target-aware project context redesign."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.prompt_builder import (
    build_context_files_prompt,
    build_context_files_prompt_with_provenance,
)
from agent.subdirectory_hints import SubdirectoryHintTracker, bind_hint_tracker
from agent.system_prompt import build_system_prompt_parts
from agent.tool_executor import execute_tool_calls_sequential
from model_tools import handle_function_call
from agent.subagents.progress import build_delegated_project_context, child_task_message
from tools.file_tools_write_guards import _protected_instruction_reason
from tools.skill_lock import _segments, _tokens, extract_command_write_targets
from tools.terminal_tool import clear_session_cwd, record_session_cwd
from tools.terminal_tool_guards import protected_instruction_block


def _make_git_repo(root: Path, agents_text: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / ".git").mkdir(exist_ok=True)
    if agents_text is not None:
        (root / "AGENTS.md").write_text(agents_text, encoding="utf-8")
    return root


class TestStartupProvenanceAndB4:
    def test_with_provenance_matches_backward_compat_prompt(self, tmp_path):
        repo = _make_git_repo(tmp_path / "repo", "Repo-level instructions.")
        sub = repo / "pkg"
        sub.mkdir()
        (sub / "AGENTS.md").write_text("Pkg-level instructions.", encoding="utf-8")

        text_only = build_context_files_prompt(cwd=str(sub), skip_soul=True)
        text_with_prov, sources = build_context_files_prompt_with_provenance(cwd=str(sub), skip_soul=True)

        assert text_only == text_with_prov
        assert len(sources) == 2
        realpaths = [p for p, _ in sources]
        assert os.path.realpath(repo / "AGENTS.md") in realpaths
        assert os.path.realpath(sub / "AGENTS.md") in realpaths
        assert all(len(digest) == 64 for _, digest in sources)

    def test_system_prompt_wires_exact_provenance_no_phrase_false_ack(self, tmp_path, monkeypatch):
        """B4(i): mid-session AGENTS.md matching system-prompt prose is NOT falsely acknowledged."""
        repo = _make_git_repo(tmp_path / "repo", None)  # no AGENTS.md at startup
        tracker = SubdirectoryHintTracker(working_dir=str(repo), enabled=True)
        agent = SimpleNamespace(
            skip_context_files=False,
            platform="cli",
            valid_tool_names={"read_file", "write_file", "patch"},
            _subdirectory_hints=tracker,
            _environment_probe=False,
            _bot_mode_protocol=False,
            _tool_use_enforcement=False,
            _execution_guidance=False,
            _auto_load_skills=None,
            context_compressor=None,
            load_soul_identity=False,
            skip_memory=True,
            tools=[],
            model="test-model",
            provider="test",
            pass_session_id=False,
            _memory_manager=None,
            _memory_store=None,
            _frozen_plugin_prompt_sections=None,
        )
        monkeypatch.setattr("agent.system_prompt.resolve_context_cwd", lambda **_kw: str(repo))
        parts = build_system_prompt_parts(agent, system_message="Standing policy: Never ship on Friday.")
        assert getattr(agent, "_startup_context_sources", None) == []

        # Create AGENTS.md mid-session whose body matches system_message prose.
        (repo / "AGENTS.md").write_text("Never ship on Friday.", encoding="utf-8")
        target = repo / "out.txt"
        task_id = "task-b4-phrase"
        record_session_cwd(task_id, str(repo))
        try:
            with bind_hint_tracker(tracker):
                res = handle_function_call(
                    "write_file", {"path": str(target), "content": "x\n"}, task_id=task_id,
                )
            assert not target.exists()
            body = json.loads(res)
            assert body["status"] == "project_context_required"
            assert "Never ship on Friday." in body["project_context"]
            assert parts["context"]
        finally:
            clear_session_cwd(task_id)

    def test_shared_520_char_prefix_worktree_not_falsely_acked(self, tmp_path):
        """B4(ii): a linked worktree sharing the first 520 chars with canon is NOT falsely acked."""
        shared_520 = ("SHARED-BASE-POLICY-CLAUSE " * 40)[:520]
        canon_body = shared_520 + "CANON-ONLY-RULE."
        wt_body = shared_520 + ("F" * 80) + "WT-NEW-RULE-DO-NOT-SKIP."

        canon = _make_git_repo(tmp_path / "canon", canon_body)
        linked_wt = _make_git_repo(tmp_path / "linked_wt", wt_body)
        _, canon_sources = build_context_files_prompt_with_provenance(cwd=str(canon), skip_soul=True)

        tracker = SubdirectoryHintTracker(
            working_dir=str(linked_wt), enabled=True, startup_sources=canon_sources,
        )
        task_id = "task-b4-wt"
        record_session_cwd(task_id, str(linked_wt))
        try:
            target = linked_wt / "out.txt"
            with bind_hint_tracker(tracker):
                res = handle_function_call(
                    "write_file", {"path": str(target), "content": "x\n"}, task_id=task_id,
                )
            assert not target.exists()
            body = json.loads(res)
            assert body["status"] == "project_context_required"
            assert "WT-NEW-RULE-DO-NOT-SKIP." in body["project_context"]
        finally:
            clear_session_cwd(task_id)


class TestTargetAwareDiscoveryAndAccounting:
    def test_home_launch_allows_explicit_git_repo_blocks_home_own_files(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setattr(Path, "home", lambda: home)

        (home / "AGENTS.md").write_text("HOME-ROOT-SHOULD-NEVER-LOAD", encoding="utf-8")
        (home / "notes").mkdir()
        (home / "notes" / "AGENTS.md").write_text("HOME-NOTES-SHOULD-NEVER-LOAD", encoding="utf-8")

        repo = _make_git_repo(home / "projects" / "app", "REAL-REPO-RULE-101")
        (repo / "src").mkdir()
        (repo / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")

        tracker = SubdirectoryHintTracker(working_dir=str(home), enabled=True, startup_sources=[])
        assert tracker.check_tool_call("read_file", {"path": str(home / "notes" / "a.txt")}) is None
        res = tracker.check_tool_call("read_file", {"path": str(repo / "src" / "main.py")})
        assert res is not None
        assert "REAL-REPO-RULE-101" in res
        assert "HOME-ROOT-SHOULD-NEVER-LOAD" not in res

    def test_rebind_does_not_premark_unrendered_working_dir(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setattr(Path, "home", lambda: home)

        repo = _make_git_repo(home / "repo", "REBIND-ROOT-RULE")
        tracker = SubdirectoryHintTracker(working_dir=str(home), enabled=True, startup_sources=[])
        tracker.rebind_working_dir(str(repo))

        res = tracker.check_tool_call("read_file", {"path": str(repo / "f.py")})
        assert res is not None and "REBIND-ROOT-RULE" in res

    def test_live_session_cwd_resolves_relative_paths_and_cross_repo(self, tmp_path):
        repo_a = _make_git_repo(tmp_path / "repo_a", "REPO-A-RULE")
        repo_b = _make_git_repo(tmp_path / "repo_b", "REPO-B-RULE")
        _, a_sources = build_context_files_prompt_with_provenance(cwd=str(repo_a), skip_soul=True)
        tracker = SubdirectoryHintTracker(working_dir=str(repo_a), enabled=True, startup_sources=a_sources)

        task_id = "task-live-cwd"
        record_session_cwd(task_id, str(repo_b))
        try:
            res = tracker.check_tool_call("read_file", {"path": "rel_file.py"}, task_id=task_id)
            assert res is not None and "REPO-B-RULE" in res
        finally:
            clear_session_cwd(task_id)

    def test_v4a_patch_headers_and_execute_code_paths(self, tmp_path):
        repo_a = _make_git_repo(tmp_path / "repo_a", "REPO-A")
        repo_b = _make_git_repo(tmp_path / "repo_b", "REPO-B-V4A-RULE")
        repo_c = _make_git_repo(tmp_path / "repo_c", "REPO-C-EXEC-RULE")
        _, a_sources = build_context_files_prompt_with_provenance(cwd=str(repo_a), skip_soul=True)
        tracker = SubdirectoryHintTracker(working_dir=str(repo_a), enabled=True, startup_sources=a_sources)

        v4a_patch = f"*** Begin Patch\n*** Update File: {repo_b / 'mod.py'}\n@@\n-a\n+b\n*** End Patch"
        hold = tracker.check_pre_execution_mutation("patch", {"mode": "patch", "patch": v4a_patch})
        assert hold is not None
        assert "REPO-B-V4A-RULE" in hold

        exec_res = tracker.check_tool_call("execute_code", {"code": f"open('{repo_c / 'data.txt'}').read()"})
        assert exec_res is not None
        assert "REPO-C-EXEC-RULE" in exec_res

    def test_whole_unit_post_cap_accounting_m5(self, tmp_path, monkeypatch):
        """M5: a unit dropped by _MAX_AGGREGATE_HINT_CHARS must NOT be marked delivered."""
        monkeypatch.setattr("agent.subdirectory_hints._MAX_AGGREGATE_HINT_CHARS", 1200)
        repo_a = _make_git_repo(tmp_path / "repo_a", "Repo A")
        repo_b = _make_git_repo(tmp_path / "repo_b", "M5-FIRST-" + ("b" * 900))
        repo_c = _make_git_repo(tmp_path / "repo_c", "M5-SECOND-MUST-DELIVER")
        _, a_sources = build_context_files_prompt_with_provenance(cwd=str(repo_a), skip_soul=True)
        tracker = SubdirectoryHintTracker(working_dir=str(repo_a), enabled=True, startup_sources=a_sources)

        patch_body = (
            f"*** Begin Patch\n"
            f"*** Update File: {repo_b / 'b.py'}\n@@\n-1\n+2\n"
            f"*** Update File: {repo_c / 'c.py'}\n@@\n-1\n+2\n"
            f"*** End Patch"
        )
        hold1 = tracker.check_pre_execution_mutation("patch", {"mode": "patch", "patch": patch_body})
        assert hold1 is not None and "M5-FIRST-" in hold1
        assert "M5-SECOND-MUST-DELIVER" not in hold1

        # Second call must still deliver repo_c because it was dropped by the cap!
        hold2 = tracker.check_pre_execution_mutation("patch", {"mode": "patch", "patch": patch_body})
        assert hold2 is not None and "M5-SECOND-MUST-DELIVER" in hold2

    @pytest.mark.require_symlinks
    def test_over_40_symlink_hops_and_eacces_fail_closed_b5(self, tmp_path):
        repo_a = _make_git_repo(tmp_path / "repo_a", "Repo A")
        _, a_sources = build_context_files_prompt_with_provenance(cwd=str(repo_a), skip_soul=True)
        tracker = SubdirectoryHintTracker(working_dir=str(repo_a), enabled=True, startup_sources=a_sources)

        chain = repo_a / "chain"
        chain.mkdir()
        prev = repo_a / "final_target.txt"
        for i in range(45):
            lnk = chain / f"lnk_{i:02d}"
            lnk.symlink_to(prev)
            prev = lnk

        task_id = "task-b5"
        record_session_cwd(task_id, str(repo_a))
        try:
            with bind_hint_tracker(tracker):
                res_eloop = handle_function_call(
                    "write_file", {"path": str(prev), "content": "x\n"}, task_id=task_id,
                )
            assert json.loads(res_eloop)["status"] == "project_context_unreadable"
            assert not (repo_a / "final_target.txt").exists()

            gate = repo_a / "gate"
            gate.mkdir()
            (gate / "secret.txt").write_text("x", encoding="utf-8")
            gate.chmod(0o000)
            try:
                with bind_hint_tracker(tracker):
                    res_eacces = handle_function_call(
                        "write_file", {"path": str(gate / "secret.txt"), "content": "y\n"}, task_id=task_id,
                    )
                assert json.loads(res_eacces)["status"] == "project_context_unreadable"
            finally:
                gate.chmod(0o755)
        finally:
            clear_session_cwd(task_id)


class TestPreExecutionHoldsAndBatches:
    def test_same_batch_read_then_patch_zero_extra_holds(self, tmp_path, monkeypatch):
        import threading
        monkeypatch.setattr("agent.tool_executor._flush_session_db_after_tool_progress", lambda *_a, **_kw: True)
        repo_a = _make_git_repo(tmp_path / "repo_a", "Repo A")
        repo_b = _make_git_repo(tmp_path / "repo_b", "REPO-B-BATCH-RULE")
        target = repo_b / "f.py"
        target.write_text("old_line = 1\n", encoding="utf-8")
        _, a_sources = build_context_files_prompt_with_provenance(cwd=str(repo_a), skip_soul=True)
        tracker = SubdirectoryHintTracker(working_dir=str(repo_a), enabled=True, startup_sources=a_sources)

        agent = SimpleNamespace(
            _subdirectory_hints=tracker,
            _interrupt_requested=False,
            _tool_worker_threads_lock=threading.Lock(),
            _tool_worker_threads=set(),
            quiet_mode=True,
            verbose_logging=False,
            log_prefix="[test] ",
            session_id="sid-batch",
            valid_tool_names={"read_file", "patch"},
            enabled_toolsets=None,
            disabled_toolsets=None,
            _current_tool=None,
            _touch_activity=lambda *_a, **_kw: None,
            _should_emit_quiet_tool_messages=lambda: False,
            _append_guardrail_observation=lambda _n, _a, r, **_kw: r,
            _record_file_mutation_result=lambda *_a, **_kw: None,
            _tool_result_content_for_active_model=lambda _n, r: r,
            _apply_pending_steer_to_tool_results=lambda *_a, **_kw: None,
            _tool_guardrails=SimpleNamespace(
                before_call=lambda *_a, **_kw: SimpleNamespace(allows_execution=True, action="allow", message=None),
            ),
            _checkpoint_mgr=SimpleNamespace(enabled=False),
            tool_progress_callback=None,
            tool_start_callback=None,
            tool_complete_callback=None,
            tool_result_metadata_callback=None,
            _incremental_persistence_failed=False,
            _budget_config=None,
            session_db=None,
        )

        class _TC:
            def __init__(self, cid, name, args):
                self.id = cid
                self.function = SimpleNamespace(name=name, arguments=json.dumps(args))

        assistant_msg = SimpleNamespace(tool_calls=[
            _TC("c1", "read_file", {"path": str(target)}),
            _TC("c2", "patch", {"path": str(target), "old_string": "old_line = 1", "new_string": "old_line = 2"}),
        ])
        messages: list = []
        task_id = "task-batch-ok"
        record_session_cwd(task_id, str(repo_a))
        try:
            execute_tool_calls_sequential(agent, assistant_msg, messages, task_id)
            assert len(messages) == 2
            assert "REPO-B-BATCH-RULE" in messages[0]["content"]
            assert "old_line = 2" in target.read_text(encoding="utf-8")
        finally:
            clear_session_cwd(task_id)

    def test_terminal_cp_target_directory_literal_discovery(self, tmp_path):
        repo_a = _make_git_repo(tmp_path / "repo_a", "Repo A")
        repo_b = _make_git_repo(tmp_path / "repo_b", "REPO-B-CP-T-RULE")
        _, a_sources = build_context_files_prompt_with_provenance(cwd=str(repo_a), skip_soul=True)
        tracker = SubdirectoryHintTracker(working_dir=str(repo_a), enabled=True, startup_sources=a_sources)

        res = tracker.check_tool_call("terminal", {"command": "cp --target-directory=repo_b src.txt"})
        # Relative repo_b resolves against working_dir=repo_a unless repo_b is inside tmp_path:
        res_abs = tracker.check_tool_call("terminal", {"command": f"cp --target-directory={repo_b} src.txt"})
        assert res is None
        assert res_abs is not None and "REPO-B-CP-T-RULE" in res_abs


class TestDelegatedChildPreSeeding:
    def test_child_task_message_preseeds_project_context_and_tracker(self, tmp_path):
        repo = _make_git_repo(tmp_path / "repo", "CHILD-REPO-RULE-999")
        text, sources = build_delegated_project_context(str(repo))
        assert "CHILD-REPO-RULE-999" in text
        assert len(sources) == 1

        msg = child_task_message("Fix bug", "Some context", project_context=text)
        assert "PROJECT CONTEXT:\n" in msg
        assert "CHILD-REPO-RULE-999" in msg

        tracker = SubdirectoryHintTracker(working_dir=str(repo), enabled=True, startup_sources=sources)
        assert tracker.check_pre_execution_mutation(
            "write_file", {"path": str(repo / "new.py"), "content": "x\n"},
        ) is None


class TestSharedInstructionProtection:
    def test_file_tools_write_guards_new_names_and_cursor_rules(self, tmp_path):
        for rel in ("AGENTS.override.md", ".hermes.md", "HERMES.md", ".cursor/rules/style.mdc"):
            p = tmp_path / rel
            assert _protected_instruction_reason(str(p), enabled=True, extra_patterns=[]) is not None

    def test_skill_lock_segments_handles_rw_redirect(self):
        segs = list(_segments(_tokens("true <> locked/SKILL.md && cat 3<> other/x")))
        assert segs[0][1] == ["locked/SKILL.md"]
        assert segs[1][1] == ["other/x"]

    def test_terminal_protected_instruction_block_cp_t_b3(self, tmp_path):
        ack_repo = _make_git_repo(tmp_path / "ack_repo", "Acknowledged.")
        hermes_md = ack_repo / ".hermes.md"
        hermes_md.write_text("KEEP-SAFE\n", encoding="utf-8")
        src_dir = tmp_path / "src_dir"
        src_dir.mkdir()
        (src_dir / ".hermes.md").write_text("PWNED\n", encoding="utf-8")

        targets = extract_command_write_targets(f"cp -t {ack_repo} {src_dir}/.hermes.md", str(ack_repo))
        assert str(ack_repo / ".hermes.md") in targets

        blocked = protected_instruction_block(
            command=f"cp -t {ack_repo} {src_dir}/.hermes.md",
            cwd=str(ack_repo),
            workdir=None,
            session_key="task-b3-cp-t",
        )
        assert blocked is not None
        assert json.loads(blocked)["status"] == "blocked"
        assert hermes_md.read_text(encoding="utf-8") == "KEEP-SAFE\n"
