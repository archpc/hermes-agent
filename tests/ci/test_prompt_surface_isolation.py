"""Regression tests for HERMES_HOME / HOME isolation in scripts/ci/prompt_surface.py."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("prompt_surface", REPO / "scripts" / "ci" / "prompt_surface.py")
assert _spec is not None and _spec.loader is not None
prompt_surface = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prompt_surface)


def _setup_fake_prod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    prod_home = tmp_path / "real_user"
    prod_hermes = prod_home / ".hermes"
    prod_hermes.mkdir(parents=True)
    prod_cfg = prod_hermes / "config.yaml"
    prod_cfg.write_text("model:\n  default: google/gemini-4-hydrogen\n  provider: nous\n", encoding="utf-8")
    monkeypatch.setattr(prompt_surface, "_real_user_homes", lambda: {prod_home.resolve()})
    return prod_home, prod_hermes, prod_cfg


def test_render_child_refuses_missing_hermes_home(tmp_path, monkeypatch):
    prod_home, _, prod_cfg = _setup_fake_prod(tmp_path, monkeypatch)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "isolated_home"))

    with pytest.raises(RuntimeError, match="HERMES_HOME"):
        prompt_surface._render_child(tmp_path / "out")

    assert not (prod_home / "plain").exists()
    assert "google/gemini-4-hydrogen" in prod_cfg.read_text(encoding="utf-8")


@pytest.mark.parametrize("subpath", [".hermes", ".hermes/profiles/opus"])
def test_render_child_refuses_production_hermes_home(tmp_path, monkeypatch, subpath):
    prod_home, _, prod_cfg = _setup_fake_prod(tmp_path, monkeypatch)
    target_hermes = prod_home / subpath
    target_hermes.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(target_hermes))
    monkeypatch.setenv("HOME", str(tmp_path / "isolated_home"))

    with pytest.raises(RuntimeError, match="production HERMES_HOME"):
        prompt_surface._render_child(tmp_path / "out")

    assert "google/gemini-4-hydrogen" in prod_cfg.read_text(encoding="utf-8")
    assert not (tmp_path / "isolated_home" / "plain").exists()
    assert not (tmp_path / "out").exists()


def test_render_child_refuses_production_home_even_with_isolated_hermes_home(tmp_path, monkeypatch):
    prod_home, _, prod_cfg = _setup_fake_prod(tmp_path, monkeypatch)
    iso_hermes = tmp_path / "iso_hermes"
    iso_hermes.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(iso_hermes))
    monkeypatch.setenv("HOME", str(prod_home))

    with pytest.raises(RuntimeError, match="production HOME"):
        prompt_surface._render_child(tmp_path / "out")

    assert not (prod_home / "plain").exists()
    assert not (prod_home / "code").exists()
    assert "google/gemini-4-hydrogen" in prod_cfg.read_text(encoding="utf-8")


def test_render_surface_refuses_unisolated_direct_call(tmp_path, monkeypatch):
    prod_home, prod_hermes, prod_cfg = _setup_fake_prod(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_HOME", str(prod_hermes))
    monkeypatch.setenv("HOME", str(prod_home))

    with pytest.raises(RuntimeError, match="production"):
        prompt_surface._render_surface(prod_home, "cli", "anthropic/claude-sonnet-4.5", False)

    assert "google/gemini-4-hydrogen" in prod_cfg.read_text(encoding="utf-8")


def test_render_child_allows_scratch_under_prod_hermes_and_isolated_home(tmp_path, monkeypatch):
    _, prod_hermes, prod_cfg = _setup_fake_prod(tmp_path, monkeypatch)
    scratch_home = prod_hermes / "cache" / "scratch" / "prompt-surface-test" / "home"
    scratch_hermes = scratch_home / ".hermes"
    scratch_hermes.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(scratch_home))
    monkeypatch.setenv("HERMES_HOME", str(scratch_hermes))

    home, hermes_home = prompt_surface._require_isolated_render_env()
    assert home == scratch_home.resolve()
    assert hermes_home == scratch_hermes.resolve()
    assert "google/gemini-4-hydrogen" in prod_cfg.read_text(encoding="utf-8")


def test_normal_render_isolates_subprocess_and_leaves_prod_config_untouched(tmp_path, monkeypatch):
    _, prod_hermes, prod_cfg = _setup_fake_prod(tmp_path, monkeypatch)
    before = prod_cfg.read_text(encoding="utf-8")
    captured_env: dict[str, str] = {}

    def fake_run(cmd, env=None, **_kwargs):
        captured_env.update(env or {})
        out_dir = Path(cmd[-1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "surfaces.json").write_text("{}\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(prompt_surface.subprocess, "run", fake_run)
    rendered = tmp_path / "rendered"
    assert prompt_surface.render(rendered) == 0

    child_home = Path(captured_env["HOME"]).resolve()
    child_hermes = Path(captured_env["HERMES_HOME"]).resolve()
    assert child_home != prod_hermes.parent.resolve()
    assert child_hermes == child_home / ".hermes"
    assert prod_cfg.read_text(encoding="utf-8") == before
