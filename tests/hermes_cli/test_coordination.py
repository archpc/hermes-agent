"""Core coordination registry tests (G2 claims + minimal G4 integration serialization).

Single-process semantics here; real multiprocess races live in
test_coordination_multiprocess.py.
"""
import json
import os
import subprocess
import time

import pytest

from hermes_cli import coordination as co


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    co._WT_CACHE.clear()
    yield tmp_path


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, check=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@t")
    _git(root, "config", "user.name", "t")
    (root / "f.txt").write_text("base\n")
    _git(root, "add", "f.txt")
    _git(root, "commit", "-qm", "base")
    return root


@pytest.fixture
def worktree(repo, tmp_path):
    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", str(wt), "-b", "side")
    return wt


# ── schema scope ───────────────────────────────────────────────────────

class TestSchemaScope:
    def test_only_two_tables_created(self):
        c = co._connect()
        try:
            tables = {
                r["name"]
                for r in c.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
        finally:
            c.close()
        assert tables == {"claims", "claim_events"}


# ── claims ─────────────────────────────────────────────────────────────

class TestClaims:
    def test_claim_then_conflict(self):
        a = co.claim("path:/x", "path", "sess-a")
        assert a["ok"] and not a["renewed"]
        b = co.claim("path:/x", "path", "sess-b")
        assert not b["ok"]
        assert b["conflict"]["owner_session"] == "sess-a"
        assert b["conflict"]["reason"] == "owner-live"

    def test_same_owner_renews_idempotently(self):
        a = co.claim("path:/x", "path", "sess-a")
        b = co.claim("path:/x", "path", "sess-a")
        assert b["ok"] and b["renewed"]
        assert b["claim_lock"] == a["claim_lock"]

    def test_release_cas_and_double_release(self):
        co.claim("path:/x", "path", "sess-a")
        wrong = co.release("path:/x", "sess-b")
        assert not wrong["ok"] and wrong["error"] == "not the owner"
        held = co.get_claim("path:/x")
        assert held and held["owner_session"] == "sess-a"
        ok = co.release("path:/x", "sess-a")
        assert ok["ok"]
        again = co.release("path:/x", "sess-a")
        assert not again["ok"] and again["error"] == "no active claim"
        assert co.claim("path:/x", "path", "sess-b")["ok"]

    def test_expired_claim_reclaimed(self):
        co.claim("path:/x", "path", "sess-a", ttl_seconds=0.05)
        time.sleep(0.1)
        res = co.claim("path:/x", "path", "sess-b")
        assert res["ok"]
        assert res["reclaimed_from"]["reason"] == "expired"

    def test_heartbeat_extends(self):
        co.claim("path:/x", "path", "sess-a", ttl_seconds=0.3)
        time.sleep(0.2)
        assert co.heartbeat("path:/x", "sess-a", ttl_seconds=0.5)
        time.sleep(0.2)
        assert not co.claim("path:/x", "path", "sess-b")["ok"]
        assert not co.heartbeat("path:/x", "sess-b")

    def test_dead_owner_reclaimed_before_ttl(self):
        co.claim("path:/x", "path", "sess-a", ttl_seconds=900)
        c = co._connect()
        try:
            c.execute("UPDATE claims SET owner_pid=?, owner_start=? WHERE resource_key=?",
                      (2**22 + 12345, 1.0, "path:/x"))
            c.commit()
        finally:
            c.close()
        res = co.claim("path:/x", "path", "sess-b")
        assert res["ok"]
        assert res["reclaimed_from"]["reason"] == "owner-dead"

    def test_unverifiable_owner_survives_until_ttl(self):
        co.claim("path:/x", "path", "sess-a", ttl_seconds=900)
        c = co._connect()
        try:
            c.execute("UPDATE claims SET owner_pid=?, owner_start=? WHERE resource_key=?",
                      (os.getpid(), 0.0, "path:/x"))
            c.commit()
        finally:
            c.close()
        res = co.claim("path:/x", "path", "sess-b")
        assert not res["ok"]

    def test_events_recorded(self):
        co.claim("path:/x", "path", "sess-a")
        co.claim("path:/x", "path", "sess-a")
        co.release("path:/x", "sess-a")
        c = co._connect_ro()
        assert c is not None
        try:
            rows = c.execute(
                "SELECT event FROM claim_events WHERE resource_key=? ORDER BY id DESC",
                ("path:/x",),
            ).fetchall()
        finally:
            c.close()
        assert [r["event"] for r in rows] == ["released", "renewed", "claimed"]


# ── enforcement boundaries ─────────────────────────────────────────────

class TestBoundaries:
    def test_linked_worktree_first_writer_claims(self, worktree):
        target = str(worktree / "a.txt")
        assert co.check_write_boundary(target, "sess-a") is None
        cl = co.get_claim(co.worktree_key(str(worktree)))
        assert cl and cl["owner_session"] == "sess-a" and cl["kind"] == "worktree"
        refusal = co.check_write_boundary(target, "sess-b")
        assert refusal and "sess-a" in refusal
        assert co.check_write_boundary(target, "sess-a") is None

    def test_canonical_checkout_not_auto_claimed(self, repo):
        target = str(repo / "a.txt")
        assert co.check_write_boundary(target, "sess-a") is None
        assert co.check_write_boundary(target, "sess-b") is None
        assert co.active_claims() == []

    def test_explicit_path_claim_blocks_subtree(self, tmp_path):
        base = tmp_path / "shared"
        base.mkdir()
        co.claim(co.path_key(str(base)), "path", "sess-a")
        assert co.check_write_boundary(str(base / "sub" / "f.txt"), "sess-b")
        assert co.check_write_boundary(str(base), "sess-b")
        assert co.check_write_boundary(str(base / "f.txt"), "sess-a") is None
        assert co.check_write_boundary(str(tmp_path / "elsewhere.txt"), "sess-b") is None

    def test_cwd_boundary(self, worktree):
        co.claim(co.worktree_key(str(worktree)), "worktree", "sess-a")
        assert co.check_cwd_boundary(str(worktree), "sess-b")
        assert co.check_cwd_boundary(str(worktree), "sess-a") is None

    def test_disabled_gate_allows_everything(self, worktree, monkeypatch):
        monkeypatch.setattr(co, "coordination_config", lambda: {"enabled": False})
        co.claim(co.worktree_key(str(worktree)), "worktree", "sess-a")
        assert co.check_write_boundary(str(worktree / "f.txt"), "sess-b") is None
        assert co.check_cwd_boundary(str(worktree), "sess-b") is None

    def test_dead_worktree_owner_reclaimed_by_writer(self, worktree):
        co.claim(co.worktree_key(str(worktree)), "worktree", "sess-a")
        c = co._connect()
        try:
            c.execute("UPDATE claims SET owner_pid=? WHERE resource_key=?",
                      (2**22 + 999, co.worktree_key(str(worktree))))
            c.commit()
        finally:
            c.close()
        assert co.check_write_boundary(str(worktree / "f.txt"), "sess-b") is None
        reclaimed = co.get_claim(co.worktree_key(str(worktree)))
        assert reclaimed and reclaimed["owner_session"] == "sess-b"


# ── integration evidence + base_sha freshness (minimal G4) ──────────────

class TestIntegration:
    def _claim_int(self, repo, owner="sess-a"):
        key = co.integration_key(str(repo), "main")
        assert co.claim(key, "integration", owner)["ok"]
        return key

    def test_merged_requires_evidence(self, repo):
        key = self._claim_int(repo)
        assert not co.release(key, "sess-a", outcome="merged")["ok"]
        assert not co.release(key, "sess-a", outcome="merged",
                              evidence={"gate_command": "make test"})["ok"]
        bad = co.release(key, "sess-a", outcome="merged",
                         evidence={"gate_command": "make test", "exit_code": 1})
        assert not bad["ok"] and "exit_code" in bad["error"]
        assert co.get_claim(key) is not None  # still held: fail closed
        ok = co.release(key, "sess-a", outcome="merged",
                        evidence={"gate_command": "make test", "exit_code": 0,
                                  "testbench_run_id": "tb_x", "review": "PR#1"})
        assert ok["ok"]
        c = co._connect_ro()
        assert c is not None
        try:
            row = c.execute(
                "SELECT detail FROM claim_events WHERE resource_key=? AND event='released' ORDER BY id DESC LIMIT 1",
                (key,),
            ).fetchone()
        finally:
            c.close()
        assert row and json.loads(row["detail"])["evidence"]["exit_code"] == 0

    def test_non_merged_release_needs_no_evidence(self, repo):
        key = self._claim_int(repo)
        assert co.release(key, "sess-a", outcome="abandoned")["ok"]

    def test_base_sha_freshness_check_on_claim(self, repo):
        key = co.integration_key(str(repo), "main")
        head = _git(repo, "rev-parse", "main").stdout.strip()
        # Stale / mismatched base_sha fails closed and does NOT claim
        bad = co.claim(key, "integration", "sess-a", base_sha="0" * 40)
        assert not bad["ok"] and "stale base_sha" in bad["error"]
        assert co.get_claim(key) is None
        # Matching base_sha succeeds
        ok = co.claim(key, "integration", "sess-a", base_sha=head)
        assert ok["ok"]
        held = co.get_claim(key)
        assert held and held["meta"].get("base_sha") == head

    def test_base_sha_fails_closed_on_git_error(self, tmp_path):
        not_a_repo = tmp_path / "not_a_repo"
        not_a_repo.mkdir()
        key = co.integration_key(str(not_a_repo), "main")
        res = co.claim(key, "integration", "sess-a", base_sha="abc123")
        assert not res["ok"] and "git rev-parse failed" in res["error"]
        assert co.get_claim(key) is None

    def test_integration_claim_serializes(self, repo):
        key = self._claim_int(repo)
        res = co.claim(key, "integration", "sess-b")
        assert not res["ok"] and res["conflict"]["owner_session"] == "sess-a"


# ── read-only / config / adversarial-review regression fixes ───────────

class TestReviewFixes:
    def test_ttl_config_honored(self, monkeypatch):
        monkeypatch.setattr(co, "coordination_config", lambda: {"claim_ttl_seconds": 7})
        res = co.claim("path:/x", "path", "s")
        assert abs(res["expires_at"] - time.time() - 7) < 2

    def test_worktree_root_walks_up_nonexistent_dirs(self, worktree):
        co.claim(co.worktree_key(str(worktree)), "worktree", "sess-a")
        deep = str(worktree / "newdir" / "deep" / "f.txt")
        refusal = co.check_write_boundary(deep, "sess-b")
        assert refusal and "sess-a" in refusal

    def test_heartbeat_owned_claims_renews_integration(self):
        key = co.integration_key("/repo", "main")
        co.claim(key, "integration", "sess-a", ttl_seconds=0.3)
        time.sleep(0.2)
        n = co.heartbeat_owned_claims("sess-a", ttl_seconds=5)
        assert n == 1
        held = co.get_claim(key)
        assert held and held["expires_at"] > time.time() + 4
        assert not co.claim(key, "integration", "sess-b")["ok"]

    def test_release_owned_claims_on_close(self, worktree):
        co.claim(co.worktree_key(str(worktree)), "worktree", "sess-a")
        co.claim("path:/shared", "path", "sess-a")
        int_key = co.integration_key("/repo", "main")
        co.claim(int_key, "integration", "sess-a")
        n = co.release_owned_claims("sess-a")
        assert n == 3
        assert co.active_claims() == []
        # integration released as abandoned, never merged
        c = co._connect_ro()
        assert c is not None
        try:
            row = c.execute("SELECT release_outcome FROM claims WHERE resource_key=?", (int_key,)).fetchone()
        finally:
            c.close()
        assert row and row["release_outcome"] == "abandoned"

    def test_prune_dead_claims(self):
        co.claim("path:/dead", "path", "sess-a", ttl_seconds=0.05)
        c = co._connect()
        try:
            c.execute("UPDATE claims SET owner_pid=? WHERE resource_key=?", (2**22 + 777, "path:/dead"))
            c.commit()
        finally:
            c.close()
        time.sleep(0.1)
        n = co.prune_dead_claims()
        assert n >= 1
        assert co.get_claim("path:/dead") is None

    def test_active_claims_ro_does_not_create_store(self, _home):
        assert not co.db_path().exists()
        assert co.active_claims_ro() == []
        assert not co.db_path().exists()

    def test_enabled_parses_string_falsey(self, monkeypatch):
        for off in ("false", "0", "no", "off", "FALSE"):
            monkeypatch.setattr(co, "coordination_config", lambda v=off: {"enabled": v})
            assert co.enabled() is False
        monkeypatch.setattr(co, "coordination_config", lambda: {"enabled": "true"})
        assert co.enabled() is True

    def test_delegated_child_bypasses_ownership(self, worktree, monkeypatch):
        co.claim(co.worktree_key(str(worktree)), "worktree", "parent-sess")
        import agent.delegation_context as dc
        monkeypatch.setattr(dc, "is_delegated_child_process_context", lambda: True)
        assert co.check_write_boundary(str(worktree / "f.txt"), "child-sess") is None
        assert co.check_cwd_boundary(str(worktree), "child-sess") is None

    @pytest.mark.parametrize("bad_branch", ["--git-dir=/tmp/evil", "-n", "main branch", ""])
    def test_option_like_or_whitespace_branch_rejected(self, repo, bad_branch):
        with pytest.raises(ValueError):
            co.integration_key(str(repo), bad_branch)
        # Also rejected if a malformed int: key is passed directly to claim()
        res = co.claim(f"int:{repo}:{bad_branch}", "integration", "sess-a", base_sha="abc")
        assert not res["ok"]
