import json
import os
import threading
import time
from pathlib import Path

import pytest

import hermes_constants
import hermes_constants_scratch as scratch_mod
from hermes_constants_scratch import promote_scratch_entry, prune_idle_entries


def test_promote_scratch_directory_preserves_mtime_and_hashes(tmp_path: Path) -> None:
    scratch = tmp_path / "cache" / "scratch"
    artifacts = tmp_path / "artifacts"
    entry = scratch / "pgo-bundle"
    (entry / "sub").mkdir(parents=True)
    prof = entry / "sub" / "pgo.profdata"
    prof.write_bytes(b"profdata-bytes")
    hist_ts = 1_700_000_000.0
    os.utime(prof, (hist_ts, hist_ts))
    os.utime(entry, (hist_ts, hist_ts))

    prov = hermes_constants.promote_scratch_entry(
        "pgo-bundle", scratch=scratch, artifacts_root=artifacts, category="pgo_profile"
    )
    assert prov["file_count"] == 1
    assert prov["category"] == "pgo_profile"
    bundle = artifacts / "pgo-bundle"
    assert (bundle / "pgo-bundle" / "sub" / "pgo.profdata").read_bytes() == b"profdata-bytes"
    assert (bundle / "MANIFEST.sha256").exists()
    loaded = json.loads((bundle / "PROVENANCE.json").read_text(encoding="utf-8"))
    assert loaded["files"]["sub/pgo.profdata"]["mtime"].startswith("2023-11-14")


def test_promote_scratch_rejects_traversal(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(ValueError):
        promote_scratch_entry(scratch, "../escape")
    with pytest.raises(FileNotFoundError):
        promote_scratch_entry(scratch, "missing")


def test_promote_scratch_collision_and_overwrite(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    artifacts = tmp_path / "artifacts"
    scratch.mkdir()
    f = scratch / "report.md"
    f.write_text("v1", encoding="utf-8")

    promote_scratch_entry(scratch, "report.md", artifacts_root=artifacts)
    f.write_text("v2", encoding="utf-8")

    with pytest.raises(FileExistsError):
        promote_scratch_entry(scratch, "report.md", artifacts_root=artifacts)
    assert (artifacts / "report.md" / "report.md").read_text(encoding="utf-8") == "v1"

    promote_scratch_entry(scratch, "report.md", artifacts_root=artifacts, overwrite=True)
    assert (artifacts / "report.md" / "report.md").read_text(encoding="utf-8") == "v2"


def test_promote_scratch_interruption_leaves_no_partial_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scratch = tmp_path / "scratch"
    artifacts = tmp_path / "artifacts"
    entry = scratch / "proto"
    entry.mkdir(parents=True)
    (entry / "a.txt").write_text("hello", encoding="utf-8")

    def boom(*_args, **_kwargs):
        raise KeyboardInterrupt("simulated mid-copy interrupt")

    monkeypatch.setattr(scratch_mod.shutil, "copytree", boom)
    with pytest.raises(KeyboardInterrupt):
        promote_scratch_entry(scratch, "proto", artifacts_root=artifacts)

    assert not (artifacts / "proto").exists()
    assert list(artifacts.glob(".tmp-promote-*")) == []


def test_promote_scratch_integrity_failure_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scratch = tmp_path / "scratch"
    artifacts = tmp_path / "artifacts"
    scratch.mkdir()
    src = scratch / "evidence.bin"
    src.write_bytes(b"trusted-bytes")

    calls = {"n": 0}

    def bad_hash(path: Path) -> str:
        calls["n"] += 1
        return "0" * 64 if calls["n"] == 1 else "f" * 64

    monkeypatch.setattr(scratch_mod, "_sha256_file", bad_hash)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        promote_scratch_entry(scratch, "evidence.bin", artifacts_root=artifacts)

    assert src.read_bytes() == b"trusted-bytes"
    assert not (artifacts / "evidence.bin").exists()
    assert list(artifacts.glob(".tmp-promote-*")) == []


def test_promote_scratch_external_symlink_policy(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    artifacts = tmp_path / "artifacts"
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    entry = scratch / "bundle"
    entry.mkdir(parents=True)
    (entry / "leak.txt").symlink_to(outside)

    with pytest.raises(ValueError, match="External symlink rejected"):
        promote_scratch_entry(scratch, "bundle", artifacts_root=artifacts)
    assert not (artifacts / "bundle").exists()

    prov = promote_scratch_entry(
        scratch, "bundle", artifacts_root=artifacts, allow_external_symlinks=True
    )
    assert prov["external_symlinks"] == [{"path": "leak.txt", "target": str(outside)}]
    assert (artifacts / "bundle" / "bundle" / "leak.txt").is_symlink()


def test_promote_scratch_concurrent_with_pruning(tmp_path: Path) -> None:
    scratch = tmp_path / "cache" / "scratch"
    artifacts = tmp_path / "artifacts"
    active = scratch / "active-research"
    stale = scratch / "stale-junk"
    active.mkdir(parents=True)
    stale.mkdir(parents=True)
    for i in range(25):
        (active / f"f{i}.bin").write_bytes(b"x" * 1024)
    stale_file = stale / "old.txt"
    stale_file.write_text("old", encoding="utf-8")
    old_ts = time.time() - 48 * 3600
    os.utime(stale_file, (old_ts, old_ts))
    os.utime(stale, (old_ts, old_ts))

    errors: list[BaseException] = []

    def run_prune() -> None:
        try:
            prune_idle_entries(scratch, 24.0, frozenset({".last_prune"}))
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=run_prune)
    t.start()
    prov = promote_scratch_entry(scratch, "active-research", artifacts_root=artifacts)
    t.join()

    assert errors == []
    assert prov["file_count"] == 25
    assert (artifacts / "active-research" / "PROVENANCE.json").exists()
    assert not stale.exists()
