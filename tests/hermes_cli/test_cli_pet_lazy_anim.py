"""The pet animation thread exists only while a pet is enabled (report 07, R2).

The default CLI config has no ``display.pet``, and the loop used to run anyway: a 6.25 Hz
thread that re-read the whole config (``load_config()`` deepcopy) every 2.5 s to discover it
had nothing to draw. These tests pin the lazy contract: no thread when disabled, a thread
when enabled, and a clean exit when ``/pet off`` (or ``hermes pets`` from another shell)
turns it back off — all without a restart.
"""

from __future__ import annotations

import threading
import time

import pytest

from agent.pet import store
from agent.pet.constants import FRAME_H, FRAME_W
from cli import HermesCLI


@pytest.fixture
def boba_like(tmp_path, monkeypatch):
    """Install a synthetic pet into a temp HERMES_HOME and return its slug."""
    from PIL import Image

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    cols, rows = 8, 9
    sheet = Image.new("RGBA", (FRAME_W * cols, FRAME_H * rows), (0, 0, 0, 0))
    for r in range(rows):
        color = (20 + r * 25, 60, 120, 255)
        for c in range(cols):
            block = Image.new("RGBA", (FRAME_W, FRAME_H), color)
            sheet.paste(block, (c * FRAME_W, r * FRAME_H))

    pet_dir = store.pets_dir() / "boba"
    pet_dir.mkdir(parents=True, exist_ok=True)
    sheet.save(pet_dir / "spritesheet.webp")
    (pet_dir / "pet.json").write_text(
        '{"id":"boba","displayName":"Boba","description":"d","spritesheetPath":"spritesheet.webp"}'
    )
    return "boba"


def _make_cli() -> HermesCLI:
    """A ``__new__`` HermesCLI with just the pet state (no __init__ cost)."""
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj._app = None
    cli_obj._pet_lock = threading.Lock()
    cli_obj._pet_enabled = False
    cli_obj._pet_anim_running = False
    cli_obj._pet_anim_thread = None
    cli_obj._pet_renderer = None
    cli_obj._pet_slug = ""
    cli_obj._pet_cols = 18
    cli_obj._pet_scale = 0.7
    cli_obj._pet_frames_cache = {}
    cli_obj._pet_kitty_cache = {}
    cli_obj._pet_kitty_image_id = 0
    cli_obj._pet_kitty_pending = ""
    cli_obj._pet_frame_idx = 0
    cli_obj._pet_cfg_checked = 0.0
    cli_obj._pet_event = ""
    cli_obj._pet_event_until = 0.0
    cli_obj._pet_reasoning = False
    cli_obj._pet_turn_error = False
    cli_obj._agent_running = False
    cli_obj._approval_state = None
    cli_obj._clarify_state = None
    cli_obj._sudo_state = None
    cli_obj._secret_state = None
    cli_obj._slash_confirm_state = None
    # Fast frame/cfg cadence so a lifecycle test costs milliseconds, not 2.5 s.
    cli_obj._PET_FRAME_INTERVAL = 0.01
    cli_obj._PET_CFG_INTERVAL = 0.0
    return cli_obj


def _wait_for(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_disabled_pet_starts_no_animation_thread(monkeypatch):
    """`hermes chat` with no display.pet must not leave a 6.25 Hz thread behind."""
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"display": {}})
    cli_obj = _make_cli()

    cli_obj._pet_start_anim()

    assert cli_obj._pet_enabled is False
    assert cli_obj._pet_anim_running is False
    assert cli_obj._pet_anim_thread is None


def test_pet_thread_starts_when_enabled_and_exits_when_disabled(boba_like, monkeypatch):
    from hermes_cli import config as config_mod

    real_load_config = config_mod.load_config
    state = {"enabled": True}

    def _load():
        cfg = real_load_config()
        cfg.setdefault("display", {})["pet"] = {"enabled": state["enabled"], "slug": boba_like}
        return cfg

    monkeypatch.setattr(config_mod, "load_config", _load)
    cli_obj = _make_cli()

    cli_obj._pet_start_anim()
    assert cli_obj._pet_enabled is True
    assert cli_obj._pet_anim_running is True
    thread = cli_obj._pet_anim_thread
    assert thread is not None and thread.is_alive()

    # `hermes pets` / `/pet off` rewrite config; the running loop's 2.5 s re-read notices
    # and must END the thread instead of waking every 0.16 s forever.
    state["enabled"] = False
    assert _wait_for(lambda: not thread.is_alive()), "pet loop kept running after disable"
    assert cli_obj._pet_anim_running is False


def test_pet_sync_anim_applies_a_toggle_without_a_restart(boba_like, monkeypatch):
    """`/pet` enabling a pet mid-session starts the loop on the next idle boundary."""
    from hermes_cli import config as config_mod

    real_load_config = config_mod.load_config
    state = {"enabled": False}

    def _load():
        cfg = real_load_config()
        cfg.setdefault("display", {})["pet"] = {"enabled": state["enabled"], "slug": boba_like}
        return cfg

    monkeypatch.setattr(config_mod, "load_config", _load)
    cli_obj = _make_cli()

    cli_obj._pet_sync_anim()
    assert cli_obj._pet_anim_thread is None

    state["enabled"] = True
    cli_obj._pet_sync_anim()
    thread = cli_obj._pet_anim_thread
    assert thread is not None and thread.is_alive()

    # Idempotent: a second sync must not stack a second thread.
    cli_obj._pet_sync_anim()
    assert cli_obj._pet_anim_thread is thread

    cli_obj._pet_stop_anim()
    assert not thread.is_alive()
    assert cli_obj._pet_anim_thread is None


def test_pet_stop_anim_is_safe_when_no_thread_ever_started(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"display": {}})
    cli_obj = _make_cli()

    cli_obj._pet_start_anim()
    cli_obj._pet_stop_anim()  # teardown path must not require a thread

    assert cli_obj._pet_anim_thread is None
    assert cli_obj._pet_anim_running is False
