"""The `hermes --version` git-spawn budget (report 05, O-2).

One `--version` used to fork 17 children (4x `git rev-parse HEAD`, two full
`status --porcelain` walks, `tag --merged`, `rev-list --count`, `remote get-url`, two
`safe.directory` probes, …). These tests pin the consolidation: version metadata is TWO
children, the update check's checkout read is TWO more, and none of them re-walks the
worktree or re-reads HEAD. The composed version string and its `.dirty` semantics are
compared against the pre-consolidation probes on the same fixture repo.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import source_check, version_info


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=cwd, text=True, capture_output=True, check=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A checkout with two stable tags and a commit after the newest one."""
    monkeypatch.delenv("HERMES_REVISION", raising=False)
    root = tmp_path / "checkout"
    root.mkdir()
    _git("init", "-q", "-b", "main", cwd=root)
    (root / "tracked.txt").write_text("0", encoding="utf-8")
    _git("add", "tracked.txt", cwd=root)
    _git("commit", "-q", "-m", "base", cwd=root)
    _git("tag", "v0.1.0", cwd=root)
    _git("commit", "-q", "--allow-empty", "-m", "one", cwd=root)
    _git("tag", "v0.2.0", cwd=root)
    _git("commit", "-q", "--allow-empty", "-m", "two", cwd=root)
    _git("remote", "add", "origin", "https://github.com/fixture/fork.git", cwd=root)
    return root


class _SpawnCensus:
    """Records the argv of every `git` child spawned through ``subprocess.run``."""

    def __init__(self, monkeypatch) -> None:
        self.calls: list[list[str]] = []
        real_run = subprocess.run

        def _run(args, *a, **kw):
            if isinstance(args, (list, tuple)) and args and str(args[0]) == "git":
                self.calls.append([str(part) for part in args[1:]])
            return real_run(args, *a, **kw)

        monkeypatch.setattr(subprocess, "run", _run)

    def __len__(self) -> int:
        return len(self.calls)


def _legacy_git_version_info(repo_dir: Path, *, include_untracked: bool = False):
    """The pre-consolidation probe sequence, kept as the equivalence oracle."""
    def run(*args: str):
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=3, cwd=str(repo_dir), check=False,
        )
        value = (result.stdout or "").strip()
        return value if result.returncode == 0 and value else None

    commit = run("rev-parse", "HEAD")
    branch = run("branch", "--show-current")
    commit_date_raw = run("log", "-1", "--format=%ct", "HEAD")
    status_args = ["git", "--no-optional-locks", "status", "--porcelain"]
    if not include_untracked:
        status_args.append("-uno")
    dirty_result = subprocess.run(status_args, capture_output=True, text=True, timeout=3,
                                  cwd=str(repo_dir), check=False)
    dirty = dirty_result.returncode == 0 and bool((dirty_result.stdout or "").strip())
    tags = run("tag", "--merged", "HEAD", "--list", "v[0-9]*")
    releases = [tag[1:] for tag in (tags or "").splitlines() if version_info.STABLE_TAG_RE.fullmatch(tag)]
    base_version = max(releases, key=lambda v: tuple(int(p) for p in v.split("."))) if releases else "unknown"
    distance = None
    if releases:
        distance = version_info._parse_nonnegative(run("rev-list", "--count", f"v{base_version}..HEAD"))
    if not releases:
        base_version, distance = version_info._calver_release_version(repo_dir) or ("unknown", None)
    short_commit = run("rev-parse", "--short=7", "HEAD")
    if base_version == "unknown" and short_commit:
        display_version = f"git.{short_commit}{'.dirty' if dirty else ''}"
    else:
        display_version = version_info._derived_version(base_version, distance, dirty, short_commit)
    return version_info.VersionInfo(
        base_version, display_version, distance, commit, branch, "git", dirty,
        int(commit_date_raw) if commit_date_raw and commit_date_raw.isdigit() else None,
    )


def test_version_metadata_costs_two_git_children(repo, monkeypatch):
    census = _SpawnCensus(monkeypatch)

    info = version_info._git_version_info(repo)

    assert len(census.calls) == 2, census.calls
    assert census.calls[0][:4] == ["--no-optional-locks", "status", "--porcelain=v2", "--branch"]
    assert census.calls[1][:2] == ["for-each-ref", "--merged=HEAD"]
    # No child re-reads HEAD or re-walks the tree the other one just walked.
    joined = [" ".join(call) for call in census.calls]
    assert not any("rev-parse" in call for call in joined), joined
    assert not any(call.endswith("status --porcelain") for call in joined), joined
    assert not any("tag --merged" in call or "rev-list" in call for call in joined), joined

    assert info.base_version == "0.2.0"
    assert info.distance == 1
    assert info.branch == "main"
    assert info.dirty is False
    assert info.commit == _git("rev-parse", "HEAD", cwd=repo)
    assert info.commit_date == int(_git("log", "-1", "--format=%ct", "HEAD", cwd=repo))


@pytest.mark.parametrize("state", ["clean", "modified", "untracked", "detached"])
def test_metadata_matches_the_legacy_probes(repo, state):
    """Same version string, distance, commit date and `dirty` answer as before."""
    if state == "modified":
        (repo / "tracked.txt").write_text("a", encoding="utf-8")
        _git("add", "tracked.txt", cwd=repo)
        _git("commit", "-q", "-m", "tracked", cwd=repo)
        (repo / "tracked.txt").write_text("b", encoding="utf-8")
    elif state == "untracked":
        (repo / "new.txt").write_text("n", encoding="utf-8")
    elif state == "detached":
        _git("checkout", "-q", "--detach", cwd=repo)

    for include_untracked in (False, True):
        new = version_info._git_version_info(repo, include_untracked=include_untracked)
        old = _legacy_git_version_info(repo, include_untracked=include_untracked)
        assert new == old, (state, include_untracked, new, old)


def test_version_string_formatting_is_unchanged(repo):
    info = version_info._git_version_info(repo)
    short = (info.commit or "")[:7]

    assert info.derived_version == f"0.2.0+1.g{short}"
    assert info.display_version == "0.2.0+1"

    (repo / "tracked.txt").write_text("y", encoding="utf-8")  # tracked edit, HEAD unchanged
    dirty = version_info._git_version_info(repo)
    assert dirty.dirty is True
    assert dirty.derived_version == f"0.2.0+1.g{short}.dirty"


def test_tagless_checkout_keeps_the_git_dot_sha_identity(tmp_path):
    root = tmp_path / "tagless"
    root.mkdir()
    _git("init", "-q", "-b", "main", cwd=root)
    _git("commit", "-q", "--allow-empty", "-m", "only", cwd=root)

    info = version_info._git_version_info(root)

    assert info.base_version == "unknown"
    assert info.derived_version == f"git.{(info.commit or '')[:7]}"


def test_update_check_reads_the_checkout_in_two_children(repo, monkeypatch):
    census = _SpawnCensus(monkeypatch)

    checkout = source_check._read_checkout(repo, "git", None)

    assert len(census.calls) == 2, census.calls
    assert census.calls[0][:3] == ["status", "--porcelain=v2", "--branch"]
    assert census.calls[1] == ["remote", "get-url", "origin"]
    assert checkout.head == _git("rev-parse", "HEAD", cwd=repo)
    assert checkout.current_branch == "main"
    assert checkout.origin == "https://github.com/fixture/fork.git"
    assert checkout.repository == "fixture/fork"
    assert checkout.dirty is False


def test_read_checkout_keeps_untracked_and_detached_semantics(repo):
    (repo / "new.txt").write_text("n", encoding="utf-8")
    assert source_check._read_checkout(repo, "git", None).dirty is True

    _git("checkout", "-q", "--detach", cwd=repo)
    detached = source_check._read_checkout(repo, "git", None)
    # `rev-parse --abbrev-ref HEAD` spelled a detached checkout "HEAD"; keep it.
    assert detached.current_branch == "HEAD"
