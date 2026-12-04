"""Positive managed ownership, fail-closed facts validation, and --dry-run for pm gc."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pytest

from pm import cli, paths
from pm.lock import Facts
from pm.package import InstallError
from pm.store import MANAGED_MARKER, Store, current_target, tree_digest


def _setup_isolated_store(tmp_path: Path, monkeypatch) -> tuple[Store, Path]:
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    store_dir = tmp_path / "runtime"
    store_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store_dir))
    monkeypatch.setattr(paths, "store_root", lambda: store_dir)
    monkeypatch.setattr(paths, "writable_store_root", lambda: store_dir)
    monkeypatch.setattr(paths, "facts_path", lambda: store_dir / "facts.json")
    monkeypatch.setattr(paths, "partials_root", lambda: tmp_path / "partials")
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    monkeypatch.setattr(cli, "repo_root", lambda: repo)
    monkeypatch.setattr(paths, "lockfile_path", lambda: tmp_path / "lock.json")
    return Store(store_dir), store_dir / "facts.json"


def _write_valid_facts(facts_path: Path, store: Store, entry_name: str = "python-3.14.0-darwin-arm64") -> None:
    entry = store.entry(entry_name)
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "bin").mkdir(exist_ok=True)
    (entry / "bin" / "python3").write_text("#!/bin/sh\n", encoding="utf-8")
    (entry / MANAGED_MARKER).write_text("1\n", encoding="utf-8")
    Facts(facts_path).record(
        "python",
        "3.14.0",
        entry_name,
        {"PATH": [str(entry / "bin")]},
        store.root,
        target=current_target(),
        artifacts=["a" * 64],
        digest=tree_digest(entry),
    )


@pytest.mark.platforms("any")
def test_store_publish_writes_ownership_marker_and_preserves_digest(tmp_path: Path):
    store = Store(tmp_path / "store")
    with store.scratch() as scratch:
        staged = scratch / "pkg"
        (staged / "bin").mkdir(parents=True)
        (staged / "bin" / "tool").write_bytes(b"binary")
        before_digest = tree_digest(staged)
        published = store.publish(staged, "tool-1.0-linux-x64")

    assert (published / MANAGED_MARKER).is_file()
    assert tree_digest(published) == before_digest


@pytest.mark.platforms("any")
def test_gc_preserves_unknown_foreign_dirs_and_removes_positively_owned(tmp_path: Path, monkeypatch):
    store, facts_path = _setup_isolated_store(tmp_path, monkeypatch)
    _write_valid_facts(facts_path, store)

    foreign_names = [
        "rea-releases",
        "rea-repo.git",
        "ghidra",
        "custom-dir",
        "python-custom-project",
        "fetch-notasha",
        ".previous-python-3.13",
        ".displaced-" + "a" * 32,
    ]
    for name in foreign_names:
        d = store.entry(name)
        (d / "data").mkdir(parents=True)
        (d / "data" / "keep.txt").write_text("keep", encoding="utf-8")

    # Positively owned via marker (even with an arbitrary name)
    marked_obsolete = store.entry("custom-marked-obsolete")
    marked_obsolete.mkdir()
    (marked_obsolete / MANAGED_MARKER).write_text("1\n", encoding="utf-8")

    # Positively owned via known PM package prefix + version + target (without marker)
    pattern_obsolete = store.entry(f"uv-0.1.0-{current_target()}")
    pattern_obsolete.mkdir()

    # Fetch cache (64-hex sha256)
    fetch_sha = hashlib.sha256(b"archive").hexdigest()
    fetch_dir = store.entry(f"fetch-{fetch_sha}")
    fetch_dir.mkdir()
    (fetch_dir / "tool.tar.gz").write_bytes(b"tar")

    # Stale staging and set-aside dirs
    staging_dir = store.entry(".staging-abandoned")
    (staging_dir / "tree").mkdir(parents=True)
    reclaim_dir = store.entry(".reclaim-1234")
    reclaim_dir.mkdir()
    set_aside_dir = store.entry(".set-aside-5678")
    set_aside_dir.mkdir()

    removed, kept = cli._gc_store(store, Facts(facts_path, strict=True))
    assert kept == 1
    assert removed == 6

    for name in foreign_names:
        assert (store.entry(name) / "data" / "keep.txt").is_file(), f"foreign dir {name} was deleted!"

    assert not marked_obsolete.exists()
    assert not pattern_obsolete.exists()
    assert not fetch_dir.exists()
    assert not staging_dir.exists()
    assert not reclaim_dir.exists()
    assert not set_aside_dir.exists()
    assert store.entry("python-3.14.0-darwin-arm64").is_dir()


@pytest.mark.platforms("any")
def test_gc_fails_closed_on_missing_facts(tmp_path: Path, monkeypatch, capsys):
    store, facts_path = _setup_isolated_store(tmp_path, monkeypatch)
    foreign = store.entry("rea-releases")
    foreign.mkdir()
    obsolete = store.entry(f"uv-0.1.0-{current_target()}")
    obsolete.mkdir()
    (obsolete / MANAGED_MARKER).write_text("1\n", encoding="utf-8")

    with pytest.raises(InstallError, match="missing facts metadata"):
        cli._gc_store(store, Facts(facts_path))

    rc = cli.cmd_gc(argparse.Namespace(dry_run=False))
    assert rc == 1
    assert "gc aborted" in capsys.readouterr().err
    assert foreign.is_dir()
    assert obsolete.is_dir()


@pytest.mark.platforms("any")
@pytest.mark.parametrize(
    "payload",
    [
        "{not valid json",
        json.dumps(["not", "a", "dict"]),
        json.dumps({"schema": 999, "packages": {}}),
        json.dumps({"schema": 1, "packages": ["wrong-type"]}),
        json.dumps({"schema": 1, "packages": {"python": "not-a-dict"}}),
    ],
)
def test_gc_fails_closed_on_malformed_facts(tmp_path: Path, monkeypatch, capsys, payload: str):
    store, facts_path = _setup_isolated_store(tmp_path, monkeypatch)
    facts_path.write_text(payload, encoding="utf-8")
    foreign = store.entry("ghidra")
    foreign.mkdir()
    obsolete = store.entry(f"uv-0.1.0-{current_target()}")
    obsolete.mkdir()
    (obsolete / MANAGED_MARKER).write_text("1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot read recorded package state"):
        cli._gc_store(store, Facts(facts_path))

    rc = cli.cmd_gc(argparse.Namespace(dry_run=False))
    assert rc == 1
    assert "gc aborted" in capsys.readouterr().err
    assert foreign.is_dir()
    assert obsolete.is_dir()
    assert facts_path.read_text(encoding="utf-8") == payload


@pytest.mark.platforms("any")
def test_gc_dry_run_reports_reasons_and_modifies_nothing(tmp_path: Path, monkeypatch, capsys):
    store, facts_path = _setup_isolated_store(tmp_path, monkeypatch)
    _write_valid_facts(facts_path, store)
    facts_before = facts_path.read_text(encoding="utf-8")

    foreign = store.entry("rea-repo.git")
    foreign.mkdir()
    obsolete = store.entry(f"uv-0.1.0-{current_target()}")
    obsolete.mkdir()
    (obsolete / MANAGED_MARKER).write_text("1\n", encoding="utf-8")
    fetch_dir = store.entry("fetch-" + "b" * 64)
    fetch_dir.mkdir()
    staging_dir = store.entry(".staging-xyz")
    staging_dir.mkdir()
    reclaim_dir = store.entry(".reclaim-abc")
    reclaim_dir.mkdir()

    rc = cli.cmd_gc(argparse.Namespace(dry_run=True))
    assert rc == 0
    out = capsys.readouterr().out

    assert f"would remove {obsolete.name} (reason: obsolete_package_entry)" in out
    assert f"would remove {fetch_dir.name} (reason: fetch_cache)" in out
    assert f"would remove {staging_dir.name} (reason: stale_staging)" in out
    assert f"would remove {reclaim_dir.name} (reason: set_aside)" in out
    assert f"preserving unknown directory {foreign.name}" in out
    assert "gc (dry-run): would remove 4, kept 1" in out

    # Nothing modified on disk
    assert foreign.is_dir()
    assert obsolete.is_dir()
    assert fetch_dir.is_dir()
    assert staging_dir.is_dir()
    assert reclaim_dir.is_dir()
    assert facts_path.read_text(encoding="utf-8") == facts_before
