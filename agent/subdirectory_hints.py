"""Progressive subdirectory hint discovery and target-aware project context.

As the agent navigates into subdirectories or targets files in another
repository via tool calls, load governing project context files (AGENTS.md,
CLAUDE.md, .cursorrules, ...) on first access — without touching the static
system prompt (prompt caching preserved). Complements startup CWD-only loading
in ``prompt_builder.py``.

Scope note on ``terminal``: terminal discovery inspects ``workdir``, the live
session cwd (``get_session_cwd``), and literal path operands extracted via
lightweight token scanning. It is best-effort literal-path discovery, NOT
arbitrary shell enforcement (no shell simulator or command-eval sandbox).
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
import shlex
import stat
import threading
from pathlib import Path
from typing import Any, Optional

from agent.prompt_builder import _find_git_root, _read_text_with_timeout, _scan_context_content, _truncate_content
from agent.search_policy import SEARCH_PRUNE_DIR_NAMES

logger = logging.getLogger(__name__)

# Same filenames as prompt_builder.py, in priority order (first match wins per dir).
_HINT_FILENAMES = ["AGENTS.override.md", "AGENTS.md", "agents.md", "CLAUDE.md", "claude.md", ".cursorrules"]
# Per-file ceiling for on-demand subdirectory hints. 32 KiB matches Codex's `project_doc_max_bytes` default.
_MAX_HINT_CHARS = 32_000
# Aggregate ceiling across multiple hint units in a single tool call / hold.
_MAX_AGGREGATE_HINT_CHARS = 64_000
_MAX_SYMLINK_HOPS = 40
_PATH_ARG_KEYS = {"path", "file_path", "workdir"}
_COMMAND_TOOLS = {"terminal"}
_MAX_ANCESTOR_WALK = 5  # ancestor levels walked per path when no git root bounds the tree

# Shared with broad recursive search probes so context discovery and search never drift into
# different dependency/cache/build trees (those hold *copies* of context files, never authoritative ones).
_EXCLUDED_DIR_NAMES = SEARCH_PRUNE_DIR_NAMES

_ACTIVE_HINT_TRACKER: contextvars.ContextVar[Optional[SubdirectoryHintTracker]] = contextvars.ContextVar(
    "_active_hint_tracker", default=None,
)


@contextlib.contextmanager
def bind_hint_tracker(tracker: Optional[SubdirectoryHintTracker]):
    """Bind *tracker* to the current context so pre-execution guards can consult it."""
    token = _ACTIVE_HINT_TRACKER.set(tracker)
    try:
        yield tracker
    finally:
        _ACTIVE_HINT_TRACKER.reset(token)


def get_active_hint_tracker() -> Optional[SubdirectoryHintTracker]:
    """Return the ``SubdirectoryHintTracker`` bound to the current execution context, if any."""
    return _ACTIVE_HINT_TRACKER.get()


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _home_contains_root(anchor: Path) -> bool:
    """True when *anchor* is ``$HOME`` or an ancestor of ``$HOME`` (e.g. ``/``)."""
    try:
        return Path.home().resolve().is_relative_to(anchor)
    except (OSError, RuntimeError):  # no resolvable home: fail closed
        return True


def _containment_root(anchor: Path, directory: Path) -> Path:
    """Directory a context/hint file found in *directory* must resolve inside: *anchor* (the project's git
    root or the session's working dir), unless *anchor* is ``$HOME`` or above. A dotfiles repo at ``$HOME``,
    or a session rooted at ``$HOME`` or ``/``, contains every file below it, including a download the agent
    unpacked, so such a file must stay inside its own *directory*."""
    return directory if _home_contains_root(anchor) else anchor


def _resolved_hint_target(hint_path: Path, working_dir: Path) -> Optional[Path]:
    """Resolved hint-file target, or None when the file must not be loaded."""
    try:
        resolved = hint_path.resolve()
    except (OSError, RuntimeError):
        return None
    try:
        inside = resolved.is_relative_to(working_dir)
    except (OSError, ValueError, RuntimeError):
        inside = False
    if not inside:
        return None
    try:
        from agent.file_safety import get_read_block_error
        blocked = get_read_block_error(str(resolved)) is not None
    except Exception:
        # Mirror context_references: a deny-list lookup that fails re-opens the
        # exact hole the check closes, so fail closed.
        return None
    return None if blocked else resolved


def _first_hint_file(directory: Path):
    """``(path, stripped content)`` of the first readable non-empty hint file
    in *directory* (priority order), or None. Unreadable files are skipped."""
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return None
    for filename in _HINT_FILENAMES:
        candidate = directory / filename
        try:
            if not candidate.is_file() or (target := _resolved_hint_target(candidate, directory)) is None:
                continue
            content = target.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeDecodeError):
            continue
        return candidate, content
    return None


def _resolve_target_bounded(
    raw_path: str, base_dir: Path, *, max_hops: int = _MAX_SYMLINK_HOPS,
) -> tuple[Optional[Path], Optional[str]]:
    """Resolve *raw_path* relative to *base_dir* with a strict symlink-hop cap.

    Unlike ``Path.resolve()`` (which can silently diverge or hit OS limits),
    this walks component-by-component via ``os.lstat``/``os.readlink`` and fails
    closed on ``EACCES``/``EPERM``/``ELOOP`` or ``> max_hops`` symlink hops.
    Non-existent trailing components (a new file to be created) are normalized
    lexically after the deepest existing ancestor.
    """
    try:
        expanded = Path(raw_path).expanduser()
        joined = expanded if expanded.is_absolute() else (base_dir / expanded)
        anchor_str = os.path.abspath(str(joined))
    except (OSError, ValueError, RuntimeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"

    parts = list(Path(anchor_str).parts)
    if not parts:
        return None, "empty path"

    # Stack of remaining path parts to process, starting after root.
    root = parts[0]
    remaining = parts[1:]
    current = root
    hops = 0

    while remaining:
        part = remaining.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            current = os.path.dirname(current.rstrip(os.sep)) or root
            continue
        candidate = os.path.join(current, part)
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            # Deepest existing ancestor reached; normalize remaining lexical tail.
            tail = [candidate]
            for rem in remaining:
                if rem in ("", "."):
                    continue
                if rem == "..":
                    if len(tail) > 1:
                        tail.pop()
                    else:
                        tail = [os.path.dirname(tail[0].rstrip(os.sep)) or root]
                else:
                    tail.append(os.path.join(tail[-1], rem))
            return Path(tail[-1]), None
        except OSError as exc:
            return None, f"{type(exc).__name__}: {exc}"

        if stat.S_ISLNK(st.st_mode):
            hops += 1
            if hops > max_hops:
                return None, f"ELOOP: exceeded {max_hops} symlink hops resolving {raw_path}"
            try:
                link_target = os.readlink(candidate)
            except OSError as exc:
                return None, f"{type(exc).__name__}: {exc}"
            target_path = link_target if os.path.isabs(link_target) else os.path.join(current, link_target)
            target_parts = list(Path(os.path.normpath(target_path)).parts)
            if target_parts and os.path.isabs(target_path):
                current = target_parts[0]
                remaining = target_parts[1:] + remaining
            else:
                remaining = target_parts + remaining
        else:
            current = candidate

    return Path(current), None


_NAV_COMMANDS = frozenset({"cd", "pushd"})
_SHELL_OPERATORS = frozenset({"&&", "||", "|", ";", "&", ";;", "|&", "(", ")"})


def _nav_targets(cmd: str) -> list:
    """Operands of `cd` / `pushd` that begin a shell segment. `cd -` and bare `cd` yield nothing."""
    lexer = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return []
    targets, segment_start = [], True
    for idx, token in enumerate(tokens):
        if token in _SHELL_OPERATORS:
            segment_start = True
            continue
        if segment_start and token in _NAV_COMMANDS:
            operand = next((t for t in tokens[idx + 1:] if t in _SHELL_OPERATORS or not t.startswith("-")), None)
            if operand and operand not in _SHELL_OPERATORS:
                targets.append(operand)
        segment_start = False
    return targets


_CONTAINER_HOMES = frozenset({Path("/home"), Path("/root"), Path("/workspace")})


def _is_home_like_working_dir(working_dir: Path) -> bool:
    """True when ``working_dir`` is a home the desktop/container fell back to — not a project."""
    home = Path.home()
    try:
        home_resolved = home.resolve()
    except (OSError, RuntimeError):
        home_resolved = home
    if working_dir in (home, home_resolved) or working_dir in _CONTAINER_HOMES or working_dir.parent in _CONTAINER_HOMES:
        return True
    for part in working_dir.parts:
        if part in (".home", "host-home", "host_home"):
            return True
    return False


_QUOTED_PATH_RE = re.compile(r"""['"]([^'"\n]+/[^'"\n]*)['"]""")


class SubdirectoryHintTracker:
    """Track which project instruction files the agent has seen and load hints on first access.

    Provenance is tracked by exact ``(realpath, sha256)`` pairs so startup-loaded
    files, worktree files sharing a prefix, and mid-session files are never
    confused. Whole-unit post-cap accounting ensures units dropped by an
    aggregate cap are never marked as delivered.
    """

    def __init__(
        self,
        working_dir: Optional[str] = None,
        *,
        enabled: bool = True,
        startup_sources: Optional[list[tuple[str, str]]] = None,
    ):
        # ``enabled=False`` mirrors ``skip_context_files``: a session that opted out of
        # AGENTS.md/CLAUDE.md injection at startup must not get the same files spliced into
        # tool results later — cron jobs relaying exact stdout leaked them to chat (#9441).
        from tools.context import host_feature_enabled
        self._lock = threading.RLock()
        self._delivered_sources: set[tuple[str, str]] = set()
        self._startup_provenance_known = startup_sources is not None
        if not host_feature_enabled("subdirectory_hints"):
            self.enabled, self.working_dir, self._home_is_working_dir = False, Path(working_dir or "/"), True
            self._loaded_dirs, self._loaded_digests = {self.working_dir}, set()
            return
        self.enabled = enabled
        self.working_dir = Path(working_dir or os.getcwd()).resolve()
        self._home_is_working_dir = _is_home_like_working_dir(self.working_dir)
        self._loaded_dirs: set[Path] = set()
        self._loaded_digests: set[str] = set()

        if startup_sources is not None:
            self.record_startup_sources(startup_sources)
        elif not self._home_is_working_dir:
            # Legacy direct instantiation without system_prompt render provenance:
            # seed the CWD's first hint file so unit tests exercising SubdirectoryHintTracker
            # directly keep their historical CWD-dedupe behavior.
            self._loaded_dirs.add(self.working_dir)
            found = _first_hint_file(self.working_dir)
            if found and found[1]:
                digest = _digest(found[1])
                self._loaded_digests.add(digest)
                self._delivered_sources.add((os.path.realpath(found[0]), digest))

    def record_startup_sources(self, sources: list[tuple[str, str]]) -> None:
        """Replace startup provenance with exact ``(realpath, sha256)`` pairs rendered into the prompt."""
        with self._lock:
            self._startup_provenance_known = True
            self._delivered_sources = {(os.path.realpath(p), d) for p, d in sources}
            self._loaded_digests = {d for _, d in self._delivered_sources}
            self._loaded_dirs = {Path(os.path.realpath(p)).parent for p, _ in self._delivered_sources}

    def rebind_working_dir(self, working_dir: str) -> None:
        """Re-anchor hint discovery to *working_dir* (a session workspace adoption).

        Does NOT pre-mark *working_dir* as loaded if startup never rendered its
        context files.
        """
        from tools.context import host_feature_enabled
        if not host_feature_enabled("subdirectory_hints"):
            return
        try:
            new_dir = Path(working_dir).expanduser().resolve()
            if not new_dir.is_dir() or _is_home_like_working_dir(new_dir):
                return
        except (OSError, ValueError, RuntimeError):
            return
        with self._lock:
            self.working_dir = new_dir
            self._home_is_working_dir = False
            self._loaded_dirs = {Path(os.path.realpath(p)).parent for p, _ in self._delivered_sources}

    def _live_working_dir(self, task_id: Optional[str] = None) -> Path:
        """Resolve relative paths against live ``get_session_cwd(task_id)`` when available."""
        try:
            from tools.terminal_tool import get_session_cwd
            live = get_session_cwd(task_id or "default")
            if isinstance(live, str) and live.strip():
                return Path(live).expanduser().resolve()
        except Exception:
            pass
        return self.working_dir

    def _project_root_for_dir(self, directory: Path) -> Optional[Path]:
        """Return the governing project root for *directory*, or None if outside scope.

        A real git root strictly below ``$HOME`` (never ``$HOME`` or ``/`` itself)
        scopes cross-repo targets and targets reached from a ``$HOME``-launched
        session. Without a git root, only directories inside a non-home
        ``self.working_dir`` are in scope.
        """
        git_root = _find_git_root(directory)
        if git_root is not None and not _is_home_like_working_dir(git_root) and not _home_contains_root(git_root):
            return git_root
        if not self._home_is_working_dir and self._within_working_dir(directory):
            return self.working_dir
        return None

    def _within_working_dir(self, path: Path) -> bool:
        try:
            return path.is_relative_to(self.working_dir)
        except (OSError, ValueError):
            try:
                path.relative_to(self.working_dir)
                return True
            except ValueError:
                return False

    def _is_excluded(self, path: Path, root: Optional[Path] = None) -> bool:
        """True when a segment *below* the project root is an excluded copy dir."""
        anchor = root or self.working_dir
        try:
            rel_parts = path.relative_to(anchor).parts
        except ValueError:
            return True
        return any(part in _EXCLUDED_DIR_NAMES for part in rel_parts)

    def _is_valid_subdir(self, path: Path) -> bool:
        """Directory inside a valid project root, not yet loaded, not an excluded copy dir."""
        try:
            if not path.is_dir():
                return False
        except OSError:
            return False
        if path in self._loaded_dirs:
            return False
        root = self._project_root_for_dir(path)
        if root is None:
            return False
        return not self._is_excluded(path, root)

    def _governing_dirs_for_resolved_path(self, resolved: Path) -> list[Path]:
        """Ordered governing directories (root -> target dir) for *resolved*."""
        try:
            target_dir = resolved.parent if (resolved.suffix or (resolved.exists() and resolved.is_file())) else resolved
        except OSError:
            target_dir = resolved.parent
        # Walk up to deepest existing directory if target_dir doesn't exist yet (new subdir).
        cur = target_dir
        while not cur.exists() and cur.parent != cur:
            cur = cur.parent
        if not cur.is_dir():
            return []
        root = self._project_root_for_dir(cur)
        if root is None:
            return []

        chain: list[Path] = []
        walk = cur
        steps = 0
        while True:
            if not self._is_excluded(walk, root):
                chain.append(walk)
            if walk == root or walk.parent == walk:
                break
            if root == self.working_dir and _find_git_root(cur) is None:
                steps += 1
                if steps >= _MAX_ANCESTOR_WALK:
                    break
            walk = walk.parent
        chain.reverse()
        return chain

    def _collect_unseen_units(
        self,
        directories: list[Path],
        *,
        fail_on_unreadable: bool = False,
    ) -> tuple[list[tuple[Path, str, str, str]], Optional[str]]:
        """Collect unseen ``(directory, realpath, digest, rendered_text)`` without mutating state."""
        units: list[tuple[Path, str, str, str]] = []
        seen_in_call: set[tuple[str, str]] = set()
        for directory in directories:
            root = self._project_root_for_dir(directory)
            if root is None or self._is_excluded(directory, root):
                continue
            containment = _containment_root(root, directory)
            for filename in _HINT_FILENAMES:
                hint_path = directory / filename
                try:
                    if not hint_path.is_file():
                        continue
                except OSError as exc:
                    if fail_on_unreadable:
                        return [], f"cannot stat {hint_path}: {exc}"
                    continue
                target = _resolved_hint_target(hint_path, containment)
                if target is None:
                    continue
                real_str = os.path.realpath(target)
                try:
                    raw = _read_text_with_timeout(target)
                except Exception as exc:
                    if fail_on_unreadable:
                        return [], f"cannot read {hint_path}: {exc}"
                    continue
                if raw is None:
                    if fail_on_unreadable:
                        return [], f"timed out or unreadable {hint_path}"
                    continue
                content = raw.strip()
                if not content:
                    continue
                digest = _digest(content)
                key = (real_str, digest)
                if key in self._delivered_sources or digest in self._loaded_digests or key in seen_in_call:
                    break  # already delivered (first matching hint file per dir)
                seen_in_call.add(key)
                scanned = _scan_context_content(content, filename)
                rel_path = self._display_path(hint_path)
                truncated = _truncate_content(
                    scanned, filename, max_chars=_MAX_HINT_CHARS, read_path=rel_path, queue_warning=False,
                )
                rendered = f"[Subdirectory context discovered: {rel_path}]\n{truncated}"
                units.append((directory, real_str, digest, rendered))
                break  # first match wins per directory
        return units, None

    def _emit_units_with_cap(self, units: list[tuple[Path, str, str, str]]) -> Optional[str]:
        """Emit units up to ``_MAX_AGGREGATE_HINT_CHARS`` and mark ONLY retained units delivered."""
        if not units:
            return None
        retained: list[str] = []
        total_chars = 0
        for directory, real_str, digest, rendered in units:
            added = len(rendered) + (2 if retained else 0)
            if retained and total_chars + added > _MAX_AGGREGATE_HINT_CHARS:
                break
            retained.append(rendered)
            total_chars += added
            self._delivered_sources.add((real_str, digest))
            self._loaded_digests.add(digest)
            self._loaded_dirs.add(directory)
        return "\n\n".join(retained) if retained else None

    def check_pre_execution_mutation(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        *,
        task_id: Optional[str] = None,
    ) -> Optional[str]:
        """Pre-execution hold for structured file mutations (``write_file``, ``patch``).

        Returns a JSON error envelope (``project_context_required`` or
        ``project_context_unreadable``) if the mutation must be held, else None.
        """
        from agent.safe_worker_policy import safe_worker_enabled
        from agent.tool_dispatch_helpers import _extract_file_mutation_targets
        from tools.context import host_feature_enabled

        if not self.enabled or safe_worker_enabled() or not host_feature_enabled("subdirectory_hints"):
            return None
        if tool_name not in {"write_file", "patch"}:
            return None
        raw_targets = _extract_file_mutation_targets(tool_name, tool_args)
        if not raw_targets:
            return None

        with self._lock:
            base_dir = self._live_working_dir(task_id)
            candidate_dirs: list[Path] = []
            seen_dirs: set[Path] = set()
            for raw in raw_targets:
                resolved, err = _resolve_target_bounded(raw, base_dir)
                if err is not None or resolved is None:
                    return json.dumps({
                        "status": "project_context_unreadable",
                        "error": f"Blocked: could not safely resolve target path {raw!r} ({err}).",
                    }, ensure_ascii=False)
                for d in self._governing_dirs_for_resolved_path(resolved):
                    if d not in seen_dirs:
                        seen_dirs.add(d)
                        candidate_dirs.append(d)

            units, read_err = self._collect_unseen_units(candidate_dirs, fail_on_unreadable=True)
            if read_err is not None:
                return json.dumps({
                    "status": "project_context_unreadable",
                    "error": f"Blocked: governing project instructions could not be read ({read_err}).",
                }, ensure_ascii=False)
            if not units:
                return None
            hints_text = self._emit_units_with_cap(units)
            if not hints_text:
                return None
            return json.dumps({
                "status": "project_context_required",
                "error": (
                    "Governing project instructions for this target have not been loaded yet. "
                    "Review `project_context` below before retrying the mutation."
                ),
                "project_context": hints_text,
            }, ensure_ascii=False)

    def check_tool_call(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        *,
        task_id: Optional[str] = None,
    ) -> Optional[str]:
        """Return formatted hint text for newly visited directories, or None."""
        from agent.safe_worker_policy import safe_worker_enabled
        from tools.context import host_feature_enabled

        if not self.enabled or safe_worker_enabled() or not host_feature_enabled("subdirectory_hints"):
            return None  # hosted: the paths name the agent's sandbox; nothing is resolved here
        with self._lock:
            dirs = self._extract_directories(tool_name, tool_args, task_id=task_id)
            if not dirs:
                return None
            units, _ = self._collect_unseen_units(dirs, fail_on_unreadable=False)
            emitted = self._emit_units_with_cap(units)
            return ("\n\n" + emitted) if emitted else None

    def _extract_directories(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        task_id: Optional[str] = None,
    ) -> list[Path]:
        """Extract ordered governing directory paths from tool call arguments."""
        base_dir = self._live_working_dir(task_id)
        candidates: list[Path] = []
        seen: set[Path] = set()

        def _add_raw(raw_path: str) -> None:
            resolved, err = _resolve_target_bounded(raw_path, base_dir)
            if err is not None or resolved is None:
                return
            for d in self._governing_dirs_for_resolved_path(resolved):
                if d not in seen:
                    seen.add(d)
                    candidates.append(d)

        for key in _PATH_ARG_KEYS:
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                _add_raw(val)

        if tool_name == "patch":
            from agent.tool_dispatch_helpers import _extract_file_mutation_targets
            for target in _extract_file_mutation_targets(tool_name, args):
                _add_raw(target)

        if tool_name in _COMMAND_TOOLS:
            # Also check live session cwd itself when terminal runs without explicit path args.
            _add_raw(str(base_dir))
            cmd = args.get("command", "")
            if isinstance(cmd, str) and cmd.strip():
                self._extract_paths_from_command(cmd, _add_raw)

        if tool_name == "execute_code":
            code = args.get("code", "")
            if isinstance(code, str) and code.strip():
                for match in _QUOTED_PATH_RE.findall(code):
                    if not match.startswith(("http://", "https://")):
                        _add_raw(match)

        return candidates

    def _extract_paths_from_command(self, cmd: str, add_fn) -> None:
        """Best-effort literal-path extraction from a shell command (not a shell simulator)."""
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
        for target in _nav_targets(cmd):
            add_fn(target)
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token.startswith("--target-directory="):
                val = token.split("=", 1)[1]
                if val:
                    add_fn(val)
            elif token in ("-t", "--target-directory") and i + 1 < len(tokens):
                add_fn(tokens[i + 1])
                i += 1
            elif token.startswith("-t") and len(token) > 2 and not token.startswith("--"):
                add_fn(token[2:])
            elif not token.startswith(("-", "http://", "https://", "git@")) and ("/" in token or "." in token):
                add_fn(token)
            i += 1

    def _load_hints_for_directory(self, directory: Path) -> Optional[str]:
        """Load the first hint file in *directory*; formatted text or None."""
        with self._lock:
            if self._project_root_for_dir(directory) is None:
                logger.debug("Skipping hint files in %s — outside project scope", directory)
                return None
            units, _ = self._collect_unseen_units([directory], fail_on_unreadable=False)
            if not units:
                self._loaded_dirs.add(directory)
                return None
            return self._emit_units_with_cap(units)

    def _display_path(self, hint_path: Path) -> str:
        """Working-dir-relative, else ``~/``-relative (POSIX rendering), else absolute."""
        try:
            return str(hint_path.relative_to(self.working_dir))
        except (ValueError, RuntimeError):
            pass
        try:
            return "~/" + hint_path.relative_to(Path.home()).as_posix()
        except (ValueError, RuntimeError):
            return str(hint_path)
