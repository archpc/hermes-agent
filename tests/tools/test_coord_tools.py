"""Tool-boundary coordination tests: compact 4-tool surface, file-write and
terminal-cwd enforcement through the REAL tool entry points.
"""
import json
import subprocess

import pytest

from hermes_cli import coordination as co
from tools import coord_tools  # registers the coord_* tools at import
from tools.registry import registry


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    co._WT_CACHE.clear()
    yield tmp_path


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, check=True)


@pytest.fixture
def worktree(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "f.txt").write_text("base\n")
    _git(repo, "add", "f.txt")
    _git(repo, "commit", "-qm", "base")
    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", str(wt), "-b", "side")
    return repo, wt


def _call(name, args, session):
    r = registry.dispatch(name, args, session_id=session, task_id=f"t-{session}")
    return r if isinstance(r, dict) else json.loads(r)


class TestCoordTools:
    def test_claim_status_release_flow(self, _home):
        r = _call("coord_claim", {"resource": str(_home / "shared"), "note": "mine"}, "sess-a")
        assert r["ok"]
        conflict = _call("coord_claim", {"resource": str(_home / "shared")}, "sess-b")
        assert not conflict["ok"] and conflict["conflict"]["owner_session"] == "sess-a"
        status = _call("coord_status", {}, "sess-a")
        assert status["ok"] and len(status["claims"]) == 1
        assert len(status["all_claims"]) == 1
        rel = _call("coord_release", {"resource": str(_home / "shared")}, "sess-a")
        assert rel["ok"]
        assert _call("coord_claim", {"resource": str(_home / "shared")}, "sess-b")["ok"]

    def test_integration_claim_base_sha_and_release_evidence_via_tool(self, worktree):
        repo, _wt = worktree
        resource = f"repo:{repo}#integrate:main"
        head = _git(repo, "rev-parse", "main").stdout.strip()
        stale = _call("coord_claim", {"resource": resource, "base_sha": "0" * 40}, "sess-a")
        assert not stale["ok"] and "stale base_sha" in stale["error"]
        assert _call("coord_claim", {"resource": resource, "base_sha": head}, "sess-a")["ok"]
        bad = _call("coord_release", {"resource": resource, "outcome": "merged"}, "sess-a")
        assert not bad["ok"]
        ok = _call("coord_release", {"resource": resource, "outcome": "merged",
                                     "evidence": {"gate_command": "true", "exit_code": 0}}, "sess-a")
        assert ok["ok"]

    def test_worktree_claim_releasable_via_wt_prefix(self, worktree):
        _repo, wt = worktree
        co.claim(co.worktree_key(str(wt)), "worktree", "sess-a")
        bad = _call("coord_release", {"resource": str(wt)}, "sess-a")
        assert not bad["ok"]
        ok = _call("coord_release", {"resource": f"wt:{wt}"}, "sess-a")
        assert ok["ok"]
        assert co.get_claim(co.worktree_key(str(wt))) is None

    def test_coord_heartbeat_renews_all(self, _home):
        _call("coord_claim", {"resource": str(_home / "a")}, "sess-a")
        _call("coord_claim", {"resource": str(_home / "b")}, "sess-a")
        r = _call("coord_heartbeat", {}, "sess-a")
        assert r["ok"] and r["renewed"] == 2
        single = _call("coord_heartbeat", {"resource": str(_home / "a")}, "sess-a")
        assert single["ok"]
        not_owner = _call("coord_heartbeat", {"resource": str(_home / "a")}, "sess-b")
        assert not not_owner["ok"]

    def test_gate_disables_tools(self, monkeypatch):
        monkeypatch.setattr(co, "coordination_config", lambda: {"enabled": False})
        assert coord_tools._gate() is False

    def test_compact_four_toolset_membership(self):
        import tools.toolsets as toolsets
        names = [t for t in toolsets._HERMES_CORE_TOOLS if t.startswith("coord_")]
        assert set(names) == {"coord_claim", "coord_release", "coord_heartbeat", "coord_status"}
        assert toolsets.TOOLSETS["coordination"]["tools"] == names
        for excluded in ("coord_send", "coord_inbox", "coord_sessions", "coord_depend"):
            assert registry.get_schema(excluded) is None


class TestFileWriteEnforcement:
    def test_write_file_second_session_refused(self, worktree):
        from tools.file_tools import write_file_tool
        _repo, wt = worktree
        first = json.loads(write_file_tool(str(wt / "a.txt"), "one", task_id="t-a", session_id="sess-a"))
        assert "error" not in first, first
        second = json.loads(write_file_tool(str(wt / "b.txt"), "two", task_id="t-b", session_id="sess-b"))
        assert "error" in second and "sess-a" in second["error"]
        assert not (wt / "b.txt").exists()
        third = json.loads(write_file_tool(str(wt / "c.txt"), "three", task_id="t-a", session_id="sess-a"))
        assert "error" not in third, third

    def test_patch_second_session_refused(self, worktree):
        from tools.file_tools import write_file_tool, patch_tool
        _repo, wt = worktree
        write_file_tool(str(wt / "a.txt"), "one", task_id="t-a", session_id="sess-a")
        r = json.loads(patch_tool(mode="replace", path=str(wt / "a.txt"),
                                  old_string="one", new_string="two",
                                  task_id="t-b", session_id="sess-b"))
        assert "error" in r and "sess-a" in r["error"]
        assert (wt / "a.txt").read_text() == "one"

    def test_canonical_checkout_shared_writes_allowed(self, worktree):
        from tools.file_tools import write_file_tool
        repo, _wt = worktree
        a = json.loads(write_file_tool(str(repo / "a.txt"), "one", task_id="t-a", session_id="sess-a"))
        b = json.loads(write_file_tool(str(repo / "b.txt"), "two", task_id="t-b", session_id="sess-b"))
        assert "error" not in a and "error" not in b
        assert co.active_claims() == []


class TestTerminalEnforcement:
    def test_workdir_owned_by_other_session_refused(self, worktree, monkeypatch):
        from tools.terminal_tool import terminal_tool
        executed: list[str] = []

        def _fake_execute(self, command, **kwargs):
            executed.append(command)
            return {"output": "hi\n", "exit_code": 0}

        monkeypatch.setattr("terminal_backends.local.LocalEnvironment.execute", _fake_execute)
        _repo, wt = worktree
        co.claim(co.worktree_key(str(wt)), "worktree", "sess-a")
        r = json.loads(terminal_tool("echo hi", task_id="t-b", session_id="sess-b",
                                     workdir=str(wt), timeout=30))
        assert r.get("error") and "sess-a" in r["error"]
        assert executed == []
        ok = json.loads(terminal_tool("echo hi", task_id="t-a", session_id="sess-a",
                                      workdir=str(wt), timeout=30))
        assert ok.get("exit_code") == 0, ok
        assert executed == ["echo hi"]
