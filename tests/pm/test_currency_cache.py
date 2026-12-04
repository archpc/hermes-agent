from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pm import client
from pm.environments import install_state_dir, runtime_facts_path


def _setup_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("model: test\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_PM_BYPASS_CURRENCY_CACHE", raising=False)

    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname = 'hermes-agent'\n", encoding="utf-8")
    (root / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    pm_dir = root / "pm"
    pm_dir.mkdir()
    lockfile = pm_dir / "lock.json"
    lockfile.write_text('{"python": "3.14"}\n', encoding="utf-8")
    monkeypatch.setattr(client.paths, "lockfile_path", lambda: lockfile)
    monkeypatch.setattr(client.paths, "repo_root", lambda: root)
    monkeypatch.setattr(client.paths, "facts_path", lambda: home / "global-facts.json")
    monkeypatch.setattr(client, "is_runtime", lambda: False)

    venv_dir = install_state_dir(root) / "environments" / "gen1"
    venv_dir.mkdir(parents=True)
    (venv_dir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    facts = runtime_facts_path(root)
    facts.parent.mkdir(parents=True, exist_ok=True)
    facts.write_text(
        json.dumps({"packages": {"venv": {"stamp": "abc", "extras": [], "environment": str(venv_dir)}}}),
        encoding="utf-8",
    )
    return home, root, venv_dir


def test_currency_cache_hit_and_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, root, venv_dir = _setup_tree(tmp_path, monkeypatch)
    calls: list[tuple[str, dict]] = []

    def fake_request(op: str, args: dict, **_kw) -> bool:
        calls.append((op, args))
        return True

    monkeypatch.setattr(client, "_request", fake_request)

    assert client.venv_is_current(project_root=root) is True
    assert len(calls) == 1
    cache_file = install_state_dir(root) / "currency-cache.json"
    assert cache_file.is_file()

    # Warm hit: zero worker requests.
    assert client.venv_is_current(project_root=root) is True
    assert len(calls) == 1

    # Explicit extras/plugins bypass cache.
    assert client.venv_is_current(extras=[], project_root=root) is True
    assert len(calls) == 2

    # Mutating uv.lock invalidates cache.
    (root / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert len(calls) == 3

    # Warm again after re-probe.
    assert client.venv_is_current(project_root=root) is True
    assert len(calls) == 3

    # Mutating config.yaml invalidates cache.
    (home / "config.yaml").write_text("model: other\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert len(calls) == 4

    # Adding a plugin manifest invalidates cache.
    plugin_dir = home / "plugins" / "demo"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert len(calls) == 5

    # Deleting pyvenv.cfg invalidates cache.
    (venv_dir / "pyvenv.cfg").unlink()
    assert client.venv_is_current(project_root=root) is True
    assert len(calls) == 6


def test_currency_cache_respects_update_guards_and_false_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, root, _venv_dir = _setup_tree(tmp_path, monkeypatch)
    verdict = True
    calls = 0

    def fake_request(_op: str, _args: dict, **_kw) -> bool:
        nonlocal calls
        calls += 1
        return verdict

    monkeypatch.setattr(client, "_request", fake_request)

    assert client.venv_is_current(project_root=root) is True
    assert calls == 1

    # Interrupted-update pending completion marker bypasses cache.
    pending = install_state_dir(root) / "source-completion-pending"
    pending.write_text("1\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 2
    pending.unlink()

    # Live update marker bypasses cache.
    import hermes_cli.update_lock as ul

    monkeypatch.setattr(ul, "read_live_update", lambda **_kw: object())
    assert client.venv_is_current(project_root=root) is True
    assert calls == 3
    monkeypatch.setattr(ul, "read_live_update", lambda **_kw: None)

    # Re-warm, then force stale verdict via uv.lock change + False response.
    assert client.venv_is_current(project_root=root) is True
    assert calls == 3
    verdict = False
    (root / "uv.lock").write_text("version = 3\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is False
    assert calls == 4
    assert not (install_state_dir(root) / "currency-cache.json").exists()


def test_currency_cache_skips_write_on_mid_probe_mutation_and_handles_corrupt_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _home, root, _venv_dir = _setup_tree(tmp_path, monkeypatch)
    cache_file = install_state_dir(root) / "currency-cache.json"
    cache_file.write_text("{corrupt", encoding="utf-8")

    def mutating_request(_op: str, _args: dict, **_kw) -> bool:
        (root / "uv.lock").write_text("mutated mid-probe\n", encoding="utf-8")
        return True

    monkeypatch.setattr(client, "_request", mutating_request)
    assert client.venv_is_current(project_root=root) is True
    # Corrupt cache was not overwritten with stale pre-mutation snapshot.
    assert cache_file.read_text(encoding="utf-8") == "{corrupt"

    # Subsequent stable probe replaces corrupt cache cleanly.
    monkeypatch.setattr(client, "_request", lambda *_a, **_kw: True)
    assert client.venv_is_current(project_root=root) is True
    assert json.loads(cache_file.read_text(encoding="utf-8"))["verdict"] is True


def test_currency_cache_invalidates_on_setup_files_and_plugin_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for Reviewer D R1 (setup.py/setup.cfg) and R2 (plugin.yaml/yml/json + member files)."""
    home, root, _venv_dir = _setup_tree(tmp_path, monkeypatch)
    calls = 0

    def fake_request(_op: str, _args: dict, **_kw) -> bool:
        nonlocal calls
        calls += 1
        return True

    monkeypatch.setattr(client, "_request", fake_request)

    assert client.venv_is_current(project_root=root) is True
    assert calls == 1

    # R1: creating and mutating setup.py and setup.cfg must invalidate cache.
    (root / "setup.py").write_text("from setuptools import setup\nsetup()\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 2
    (root / "setup.cfg").write_text("[metadata]\nname = hermes-agent\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 3

    # R2: plugin.yaml, plugin.yml, plugin.json edits must invalidate cache.
    p1 = home / "plugins" / "native-plug"
    p1.mkdir(parents=True)
    (p1 / "plugin.yaml").write_text("name: native-plug\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 4
    (p1 / "plugin.yaml").write_text("name: native-plug\ndependencies: [httpx]\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 5

    p2 = home / "plugins" / "portable-plug"
    p2.mkdir(parents=True)
    (p2 / "plugin.json").write_text('{"name": "portable-plug"}\n', encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 6

    # R2: editing a non-manifest source file or symlink inside a pyproject.toml plugin must invalidate.
    p3 = home / "plugins" / "pkg-plug"
    p3.mkdir(parents=True)
    (p3 / "pyproject.toml").write_text("[project]\nname = 'pkg-plug'\n", encoding="utf-8")
    (p3 / "mod.py").write_text("X = 1\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 7
    assert client.venv_is_current(project_root=root) is True
    assert calls == 7  # warm hit

    (p3 / "mod.py").write_text("X = 22\n", encoding="utf-8")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 8

    link = p3 / "alias.py"
    link.symlink_to("mod.py")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 9
    os.unlink(link)
    link.symlink_to("other.py")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 10


def test_currency_cache_bypassed_on_named_state_nix_or_remote_backend(tmp_path, monkeypatch):
    """Bypass currency-cache.json when HERMES_INSTALL_STATE_DIR, nix_package(), or remote config backend is active."""
    import pm.client as client
    import pm.nix_admission as nix_admission

    home, root, _venv_dir = _setup_tree(tmp_path, monkeypatch)
    calls = 0

    def fake_request(op, payload, **kwargs):
        nonlocal calls
        calls += 1
        return True

    monkeypatch.setattr(client, "_request", fake_request)

    # Warm the cache first.
    assert client.venv_is_current(project_root=root) is True
    assert client.venv_is_current(project_root=root) is True
    assert calls == 1

    # 1. named_install_state_dir() -> HERMES_INSTALL_STATE_DIR
    monkeypatch.setenv("HERMES_INSTALL_STATE_DIR", str(tmp_path / "named-state"))
    assert client.venv_is_current(project_root=root) is True
    assert calls == 2
    monkeypatch.delenv("HERMES_INSTALL_STATE_DIR")

    # 2. nix_package() is not None
    monkeypatch.setattr(nix_admission, "nix_package", lambda: object())
    assert client.venv_is_current(project_root=root) is True
    assert calls == 3
    monkeypatch.setattr(nix_admission, "nix_package", lambda: None)

    # 3. Remote config backend active
    monkeypatch.setenv("HERMES_CONFIG_BACKEND", "http")
    assert client.venv_is_current(project_root=root) is True
    assert calls == 4
