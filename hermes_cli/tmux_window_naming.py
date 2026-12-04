"""Conservative contextual tmux window naming for interactive classic CLI sessions.

All tmux interactions are targeted by ``TMUX_PANE`` (no global tmux config
changes, no ``allow-rename`` requirement), bounded by short subprocess timeouts,
and strictly guarded against:

* non-tmux / non-interactive / one-shot runs (no-op unless explicitly activated);
* ``hermes-tmux``-managed windows/panes (any ``@hx`` / ``@hx_*`` option -> no-op);
* shared windows (``#{window_panes} > 1`` -> no-op on rename and restore);
* concurrent Hermes instances (``@hermes_win_owner`` with live PID -> no-op,
  dead PID -> treated as stale);
* manual user renames (``#{window_name} != _last_set_name`` -> stops updating
  and preserves the user's manual name on exit).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Mapping, Optional

logger = logging.getLogger(__name__)

OWNER_OPTION = "@hermes_win_owner"
HERMES_TMUX_PREFIX = "@hx"
MAX_WINDOW_NAME_LEN = 32
DEFAULT_TMUX_TIMEOUT = 0.5

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def _sanitize_label(raw: Optional[str]) -> str:
    """Strip escape/control chars and collapse whitespace to a single line."""
    if not raw:
        return ""
    cleaned = _ANSI_ESCAPE_RE.sub("", str(raw))
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def format_tmux_window_name(
    title: Optional[str],
    cwd: Optional[str] = None,
    max_len: int = MAX_WINDOW_NAME_LEN,
) -> str:
    """Format ``hermes: <title>`` (or ``hermes: <cwd_basename>`` when untitled)."""
    label = _sanitize_label(title)
    if not label:
        try:
            cwd_path = Path(cwd) if cwd else Path.cwd()
            label = _sanitize_label(cwd_path.name)
        except OSError:
            label = ""
    full = f"hermes: {label}" if label else "hermes"
    if max_len > 1 and len(full) > max_len:
        full = full[: max_len - 1].rstrip() + "…"
    return full


def _safe_getcwd() -> str:
    try:
        return os.getcwd()
    except OSError:
        return ""


def _normalize_key(title: Optional[str], cwd: Optional[str]) -> tuple[Optional[str], str]:
    norm_cwd = cwd if cwd is not None else _safe_getcwd()
    norm_title = _sanitize_label(title) or None
    return (norm_title, norm_cwd)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _parse_owner(raw: Optional[str]) -> Optional[tuple[str, int]]:
    if not raw:
        return None
    text = raw.strip()
    if ":" not in text:
        return None
    pane_id, pid_str = text.rsplit(":", 1)
    if not pane_id:
        return None
    try:
        pid = int(pid_str)
    except ValueError:
        return None
    if pid <= 0:
        return None
    return pane_id, pid


def _has_hx_option(options_output: str) -> bool:
    for line in (options_output or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        opt_name = stripped.split(None, 1)[0]
        if opt_name == HERMES_TMUX_PREFIX or opt_name.startswith(f"{HERMES_TMUX_PREFIX}_"):
            return True
    return False


class TmuxWindowNamer:
    """Lifecycle manager for one interactive CLI process's tmux window title."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active = False
        self._pane_id: Optional[str] = None
        self._pid: int = 0
        self._owner_token: str = ""
        self._tmux_bin: Optional[str] = None
        self._orig_window_name: Optional[str] = None
        self._orig_auto_rename: Optional[str] = None
        self._baseline_captured = False
        self._last_set_name: Optional[str] = None
        self._user_renamed = False
        self._last_key: Optional[tuple[Optional[str], str]] = None
        self._inflight_key: Optional[tuple[Optional[str], str]] = None

    @property
    def is_active(self) -> bool:
        with self._state_lock:
            return self._active

    def _run_tmux(self, *args: str, timeout: float = DEFAULT_TMUX_TIMEOUT) -> tuple[int, str]:
        binary = self._tmux_bin
        if not binary:
            return 127, ""
        try:
            proc = subprocess.run(
                [binary, *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            out = proc.stdout or ""
            return proc.returncode, out.rstrip("\n")
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("tmux %s failed: %s", args[0] if args else "", exc)
            return 1, ""

    def _query_window_state(self) -> Optional[dict]:
        if not self._pane_id:
            return None
        rc, out = self._run_tmux(
            "display-message",
            "-p",
            "-t",
            self._pane_id,
            "#{window_id}\t#{window_panes}\t#{window_name}\t#{automatic-rename}",
        )
        if rc != 0 or not out:
            return None
        parts = out.split("\t", 3)
        if len(parts) < 4 or not parts[0].strip():
            return None
        try:
            panes = int(parts[1].strip())
        except ValueError:
            return None
        auto_raw = parts[3].strip().lower()
        auto_rename = "on" if auto_raw in ("1", "on") else "off"
        return {
            "window_id": parts[0].strip(),
            "panes": panes,
            "window_name": parts[2],
            "auto_rename": auto_rename,
        }

    def _is_hermes_tmux_managed(self) -> bool:
        if not self._pane_id:
            return True
        rc_w, out_w = self._run_tmux("show-options", "-w", "-t", self._pane_id)
        if rc_w != 0 or _has_hx_option(out_w):
            return True
        rc_p, out_p = self._run_tmux("show-options", "-p", "-t", self._pane_id)
        if rc_p == 0 and _has_hx_option(out_p):
            return True
        return False

    def _read_owner(self) -> Optional[str]:
        if not self._pane_id:
            return None
        rc, out = self._run_tmux("show-options", "-wv", "-t", self._pane_id, OWNER_OPTION)
        if rc != 0:
            return None
        val = out.strip()
        return val or None

    def _check_and_claim_owner(self) -> bool:
        if not self._pane_id:
            return False
        current_owner = self._read_owner()
        if current_owner == self._owner_token:
            return True
        if current_owner is not None:
            parsed = _parse_owner(current_owner)
            if parsed is not None:
                _other_pane, other_pid = parsed
                if other_pid != self._pid and _is_pid_alive(other_pid):
                    return False
        rc, _ = self._run_tmux("set-option", "-w", "-t", self._pane_id, OWNER_OPTION, self._owner_token)
        return rc == 0

    def activate(
        self,
        title: Optional[str] = None,
        cwd: Optional[str] = None,
        *,
        environ: Optional[Mapping[str, str]] = None,
    ) -> bool:
        env = os.environ if environ is None else environ
        if not env.get("TMUX") or not env.get("TMUX_PANE"):
            return False
        tmux_bin = shutil.which("tmux")
        if not tmux_bin:
            return False
        with self._lock:
            with self._state_lock:
                self._active = True
                self._user_renamed = False
                self._last_key = None
                self._inflight_key = None
            self._pane_id = env["TMUX_PANE"]
            self._pid = os.getpid()
            self._owner_token = f"{self._pane_id}:{self._pid}"
            self._tmux_bin = tmux_bin
            self._orig_window_name = None
            self._orig_auto_rename = None
            self._baseline_captured = False
            self._last_set_name = None
        return self.update(title=title, cwd=cwd, force=True)

    def needs_update(self, title: Optional[str] = None, cwd: Optional[str] = None) -> bool:
        """Fast in-memory check before spawning a background update thread."""
        key = _normalize_key(title, cwd)
        with self._state_lock:
            if not self._active or self._user_renamed:
                return False
            if self._last_key == key or self._inflight_key == key:
                return False
            return True

    def _try_claim_async(
        self, title: Optional[str] = None, cwd: Optional[str] = None
    ) -> Optional[tuple[Optional[str], str]]:
        """Atomically check if an async update is needed and mark its key in flight."""
        key = _normalize_key(title, cwd)
        with self._state_lock:
            if not self._active or self._user_renamed:
                return None
            if self._last_key == key or self._inflight_key == key:
                return None
            self._inflight_key = key
            return key

    def _clear_inflight(self, key: tuple[Optional[str], str]) -> None:
        with self._state_lock:
            if self._inflight_key == key:
                self._inflight_key = None

    def _run_async_update(
        self, title: Optional[str], cwd: Optional[str], key: tuple[Optional[str], str]
    ) -> None:
        try:
            self.update(title=title, cwd=cwd)
        finally:
            self._clear_inflight(key)

    def update(
        self,
        title: Optional[str] = None,
        cwd: Optional[str] = None,
        *,
        force: bool = False,
    ) -> bool:
        key = _normalize_key(title, cwd)
        with self._lock:
            with self._state_lock:
                if not self._active or self._user_renamed:
                    return False
                if not force and self._last_key == key:
                    return False
            if not self._pane_id or not self._tmux_bin:
                return False

            state = self._query_window_state()
            if state is None:
                with self._state_lock:
                    self._last_key = key
                return False
            if state["panes"] > 1:
                with self._state_lock:
                    self._last_key = key
                return False
            if self._is_hermes_tmux_managed():
                with self._state_lock:
                    self._active = False
                return False

            if (
                self._baseline_captured
                and self._last_set_name is not None
                and state["window_name"] != self._last_set_name
            ):
                with self._state_lock:
                    self._user_renamed = True
                return False

            if not self._check_and_claim_owner():
                with self._state_lock:
                    self._last_key = key
                return False

            if not self._baseline_captured:
                self._orig_window_name = state["window_name"]
                self._orig_auto_rename = state["auto_rename"]
                self._baseline_captured = True

            target_name = format_tmux_window_name(key[0], key[1])
            with self._state_lock:
                self._last_key = key

            if state["window_name"] == target_name:
                self._last_set_name = target_name
                return True

            rc, _ = self._run_tmux("rename-window", "-t", self._pane_id, "--", target_name)
            if rc == 0:
                self._last_set_name = target_name
                return True
            return False

    def restore(self) -> bool:
        with self._lock:
            with self._state_lock:
                active = self._active
            if not active or not self._pane_id or not self._tmux_bin:
                with self._state_lock:
                    self._active = False
                    self._inflight_key = None
                return False
            try:
                if not self._baseline_captured:
                    return False

                state = self._query_window_state()
                if state is None:
                    return False

                owner = self._read_owner()
                if owner is not None and owner != self._owner_token:
                    return False

                if state["panes"] > 1:
                    if owner == self._owner_token:
                        self._run_tmux("set-option", "-wu", "-t", self._pane_id, OWNER_OPTION)
                    return False

                if self._is_hermes_tmux_managed():
                    return False

                if self._user_renamed or (
                    self._last_set_name is not None and state["window_name"] != self._last_set_name
                ):
                    if owner == self._owner_token:
                        self._run_tmux("set-option", "-wu", "-t", self._pane_id, OWNER_OPTION)
                    return False

                if self._orig_window_name is not None:
                    self._run_tmux("rename-window", "-t", self._pane_id, "--", self._orig_window_name)
                if self._orig_auto_rename in ("on", "off"):
                    # Must run AFTER rename-window, because rename-window forces automatic-rename off.
                    self._run_tmux(
                        "set-option", "-w", "-t", self._pane_id, "automatic-rename", self._orig_auto_rename
                    )
                if owner == self._owner_token:
                    self._run_tmux("set-option", "-wu", "-t", self._pane_id, OWNER_OPTION)
                return True
            finally:
                with self._state_lock:
                    self._active = False
                    self._inflight_key = None


_NAMER = TmuxWindowNamer()


def get_tmux_window_namer() -> TmuxWindowNamer:
    return _NAMER


def activate_tmux_window_naming(title: Optional[str] = None, cwd: Optional[str] = None) -> bool:
    return _NAMER.activate(title=title, cwd=cwd)


def update_tmux_window_name(
    title: Optional[str] = None,
    cwd: Optional[str] = None,
    *,
    async_update: bool = False,
) -> bool:
    if async_update:
        key = _NAMER._try_claim_async(title=title, cwd=cwd)
        if key is None:
            return False
        try:
            threading.Thread(
                target=_NAMER._run_async_update,
                args=(title, cwd, key),
                daemon=True,
                name="tmux-window-rename",
            ).start()
        except Exception:
            _NAMER._clear_inflight(key)
            raise
        return True
    if not _NAMER.needs_update(title=title, cwd=cwd):
        return False
    return _NAMER.update(title=title, cwd=cwd)


def restore_tmux_window_name() -> bool:
    return _NAMER.restore()
