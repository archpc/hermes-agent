"""Canonical runtime identity for Hermes.

Resolution order:
1. Install stamp (``install-stamp.json``) — written at build time by
   ``scripts/write_install_stamp.py`` for every packager (Docker, Nix, and
   the desktop app). The stamp is authoritative
   for packaged builds.
2. Live git — for unstamped source/dev installs with a ``.git`` directory.
3. Unknown — no stamp and no git. The provenance is unknown.
"""

from __future__ import annotations

import json
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from hermes_cli.steward import UPDATE_MECHANISMS
from hermes_cli.update_channel import STABLE_TAG_RE
from hermes_cli._startup_fast import project_root_str


@dataclass(frozen=True)
class VersionInfo:
    base_version: str
    derived_version: str
    distance: int | None
    commit: str | None
    branch: str | None
    source: Literal["build", "commit-build", "ci", "docker", "fallback", "git", "local", "nix", "unknown"]
    dirty: bool = False
    commit_date: int | None = None
    distribution: Literal["docker", "nix", "desktop-app"] | None = None

    @property
    def display_version(self) -> str:
        """``<base>+<distance>`` when a release is known, else the derived identity.
        Keep a tagless checkout's ``git.<sha>`` rather than reducing it to unknown.
        """
        if self.base_version == "unknown":
            return self.derived_version
        return _derived_version(self.base_version, self.distance)


def _derived_version(
    base_version: str,
    distance: int | None,
    dirty: bool = False,
    short_commit: str | None = None,
) -> str:
    if distance and distance > 0:
        suffix = f"{distance}.g{short_commit}" if short_commit else str(distance)
        return f"{base_version}+{suffix}{'.dirty' if dirty and short_commit else ''}"
    if dirty and distance is None:
        return f"{base_version}+?"
    return base_version


def _git_unusable(cwd: Path | None = None) -> bool:
    """Missing git, or macOS's uninstalled CLT stub (any launch opens Apple's install dialog)."""
    from hermes_cli._subprocess_compat import _git_argv0_unusable

    return _git_argv0_unusable(["git"], cwd=cwd)


def _run_git(repo_dir: Path, *args: str) -> str | None:
    if _git_unusable(repo_dir):
        return None
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            timeout=3, cwd=str(repo_dir), check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = (result.stdout or "").strip()
    return value if result.returncode == 0 and value else None


def _resolve_repo_dir() -> Path | None:
    """Use the executing checkout before a profile's optional clone."""
    repo_dir = Path(project_root_str())
    if (repo_dir / ".git").exists():
        return repo_dir
    # The PROCESS home: this is the running code's identity and is cached
    # process-wide, so a profile's context-local override must not pick it.
    from hermes_constants import get_process_hermes_home

    candidate = get_process_hermes_home() / "hermes-agent"
    if (candidate / ".git").exists():
        return candidate
    return None


def _parse_nonnegative(value: str | None) -> int | None:
    try:
        parsed = int(value or "")
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _calver_release_version(repo_dir: Path) -> tuple[str, int] | None:
    """The version the nearest CalVer release shipped, and the commits since it.

    Releases before semver tags existed are tagged ``vYYYY.M.D`` only; the
    version users actually run is in that tag's pyproject. Without this, a
    checkout past such a release would compare as "unknown" against plugins'
    ``requires_hermes``.
    """
    described = _run_git(repo_dir, "describe", "--tags", "--long", "--match", "v2[0-9][0-9][0-9].*", "HEAD")
    if not described:
        return None
    tag, count, _ = described.rsplit("-", 2)
    distance = _parse_nonnegative(count)
    try:
        project = tomllib.loads(_run_git(repo_dir, "show", f"{tag}:pyproject.toml") or "").get("project", {})
    except tomllib.TOMLDecodeError:
        return None
    version = project.get("version")
    if distance is None or not isinstance(version, str) or not STABLE_TAG_RE.fullmatch(f"v{version}"):
        return None
    return version, distance


# --- Install stamp reader ---------------------------------------------------

def _resolve_stamp_file() -> Path | None:
    """The executing tree's stamp (pm.paths.install_stamp_path owns the location)."""
    from pm.paths import install_stamp_path, repo_root

    p = install_stamp_path(repo_root())
    return p if p.is_file() else None


def _stamp_version_info() -> VersionInfo | None:
    """Read provenance from a build-time install stamp."""
    stamp_file = _resolve_stamp_file()
    if stamp_file is None:
        return None
    try:
        raw = stamp_file.read_text(encoding="utf-8-sig")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict) or "commit" not in data:
        return None

    # updateMechanism is required in every stamp. A stamp without it means
    # the writing build lane must be fixed, not tolerated.
    if data.get("updateMechanism") not in UPDATE_MECHANISMS:
        raise RuntimeError(
            f"install-stamp.json at {stamp_file} is missing a valid "
            f"'updateMechanism' (one of {', '.join(UPDATE_MECHANISMS)}). The "
            "build lane that wrote this stamp must pass --update-mechanism to "
            "scripts/write_install_stamp.py (or bake the field directly)."
        )
    # A light artifact ships no Python runtime. Reading a light stamp from
    # a Python process means the artifact was mispackaged.
    if data.get("payload") == "light":
        raise RuntimeError(
            f"install-stamp.json at {stamp_file} marks this artifact as 'light' "
            "(no agent runtime). No Python process can legitimately run from a "
            "light artifact — this build is mispackaged."
        )

    commit = data.get("commit") or None
    if not commit or set(commit) == {"0"}:
        # All-zero placeholder = fallback stamp, not real provenance.
        return None
    stamp_source = str(data.get("source") or "")
    if stamp_source == "git" and (stamp_file.parent / ".git").exists():
        live_commit = _run_git(stamp_file.parent, "rev-parse", "HEAD")
        if live_commit and live_commit != commit:
            return None

    base_version = data.get("baseVersion") or "unknown"
    display_version = data.get("displayVersion") or base_version
    distance = data.get("distance")
    if isinstance(distance, str):
        distance = _parse_nonnegative(distance)

    # ``source`` describes build provenance, while ``distribution`` identifies
    # the package form users installed. Keep both facts intact for support.
    source = (
        cast(Literal["build", "commit-build", "ci", "docker", "fallback", "git", "local", "nix", "unknown"], stamp_source)
        if stamp_source in {"commit-build", "ci", "docker", "fallback", "git", "local", "nix"}
        else "build"
    )
    distribution = data.get("distribution")
    if distribution not in {"docker", "nix", "desktop-app"}:
        distribution = None

    commit_date = data.get("commitDate")
    if not isinstance(commit_date, int):
        commit_date = None

    return VersionInfo(
        base_version,
        display_version,
        distance if isinstance(distance, int) else None,
        commit,
        data.get("branch") or None,
        source,
        bool(data.get("dirty")),
        commit_date,
        distribution,
    )


# --- Git provenance (source/dev installs) -----------------------------------


def _git_version_info(repo_dir: Path, *, include_untracked: bool = False) -> VersionInfo:
    """Provenance for a source checkout in TWO `git` children (was seven).

    Child 1 answers HEAD + branch + dirtiness from `status --porcelain=v2 --branch`
    (its `# branch.oid` / `# branch.head` header replaces `rev-parse HEAD`,
    `rev-parse --abbrev-ref` and the separate dirty walk). Child 2 answers the merged
    stable tag list, the commit distance to each, HEAD's commit date and the short sha
    from one `for-each-ref` pass — `%(ahead-behind:HEAD)` *is* `rev-list --count tag..HEAD`
    and the current branch ref carries HEAD's committer date and `%(objectname:short=7)`.

    Anything the consolidated pass cannot answer (git older than the `ahead-behind` atom,
    a detached HEAD with no branch ref) falls back to the previous probes, so the reported
    version string, its `.dirty` suffix and ``commit_date`` are byte-identical.
    """
    commit, branch, dirty = _git_head_state(repo_dir, include_untracked=include_untracked)
    commit_date_raw, short_commit, tag_distances = _git_release_metadata(repo_dir, branch)

    commit_date: int | None = None
    if commit_date_raw and commit_date_raw.isdigit():
        commit_date = int(commit_date_raw)
    releases = sorted(
        (tag[1:] for tag in tag_distances if STABLE_TAG_RE.fullmatch(tag)),
        key=lambda value: tuple(int(part) for part in value.split(".")),
    )
    base_version = releases[-1] if releases else "unknown"
    distance = tag_distances.get(f"v{base_version}") if releases else None
    if not releases:
        base_version, distance = _calver_release_version(repo_dir) or ("unknown", None)
    if base_version != "unknown" and distance is None:
        # A merged tag with no `ahead-behind` reading (very old git): count it the old way.
        distance = _parse_nonnegative(
            _run_git(repo_dir, "rev-list", "--count", f"v{base_version}..HEAD"))
    if not short_commit and commit:
        short_commit = commit[:7]
    if base_version == "unknown" and short_commit:
        display_version = f"git.{short_commit}{'.dirty' if dirty else ''}"
    else:
        display_version = _derived_version(base_version, distance, dirty, short_commit)

    return VersionInfo(
        base_version, display_version, distance, commit, branch, "git", dirty, commit_date
    )


def _git_head_state(repo_dir: Path, *, include_untracked: bool = False) -> tuple[str | None, str | None, bool]:
    """``(commit, branch, dirty)`` from ONE `status --porcelain=v2 --branch` child.

    ``--no-optional-locks`` keeps the read-only probe off the index lock (#132089); ``dirty``
    keeps `status --porcelain` semantics for the caller's ``include_untracked`` choice:
    a tracked-only diff by default (the banner path must not walk a cold tree), untracked
    files counting when an install stamp or the updater asks.
    """
    args = ["--no-optional-locks", "status", "--porcelain=v2", "--branch"]
    if not include_untracked:
        args.append("--untracked-files=no")
    raw = _run_git(repo_dir, *args)
    if not raw:
        commit = _run_git(repo_dir, "rev-parse", "HEAD")
        branch = _run_git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD") if commit else None
        if branch == "HEAD":
            branch = None
        return commit, branch, False
    commit: str | None = None
    branch: str | None = None
    dirty = False
    for line in raw.splitlines():
        if line.startswith("# branch.oid "):
            value = line[len("# branch.oid "):].strip()
            commit = value if value and value != "(initial)" else None
        elif line.startswith("# branch.head "):
            value = line[len("# branch.head "):].strip()
            # `branch --show-current` answered nothing for a detached HEAD (and for a repo
            # with no commit yet): both stay None so formatters keep handling a missing branch.
            branch = None if value in ("(detached)", "(unknown)") else value
        elif line and not line.startswith("# "):
            dirty = True
    return commit, branch, dirty


# `%(ahead-behind:<rev>)` == "<ahead> <behind>" against HEAD; for a merged tag the behind
# count is exactly `rev-list --count <tag>..HEAD`, and the branch ref carries HEAD's own
# committer date and short object name.
_REF_METADATA_FORMAT = "%(refname)\t%(objectname:short=7)\t%(committerdate:unix)\t%(ahead-behind:HEAD)"


def _git_release_metadata(
    repo_dir: Path, branch: str | None
) -> tuple[str | None, str | None, dict[str, int | None]]:
    """``(commit_date, short_commit, {tag: distance})`` — ONE `for-each-ref`, with fallbacks."""
    patterns = ["refs/tags/v[0-9]*"]
    if branch and branch != "HEAD":
        patterns.append(f"refs/heads/{branch}")
    raw = _run_git(repo_dir, "for-each-ref", "--merged=HEAD", f"--format={_REF_METADATA_FORMAT}", *patterns)
    if raw:
        commit_date: str | None = None
        short_commit: str | None = None
        distances: dict[str, int | None] = {}
        branch_ref = f"refs/heads/{branch}" if branch and branch != "HEAD" else None
        for line in raw.splitlines():
            parts = line.split("\t")
            if len(parts) != 4:
                continue
            ref, short, when, ahead_behind = parts
            if branch_ref and ref == branch_ref:
                short_commit = short or None
                commit_date = when or None
                continue
            if ref.startswith("refs/tags/"):
                behind = ahead_behind.split()[-1] if ahead_behind else ""
                distances[ref[len("refs/tags/"):]] = (
                    int(behind) if behind.isdigit() else None)
        if commit_date is None:
            # Detached HEAD (no branch ref to ask): one extra probe, detached checkouts only.
            commit_date = _run_git(repo_dir, "log", "-1", "--format=%ct", "HEAD")
        return commit_date, short_commit, distances
    # git without the `ahead-behind` atom: the pre-consolidation probes, unchanged.
    tags = _run_git(repo_dir, "tag", "--merged", "HEAD", "--list", "v[0-9]*")
    names = [tag for tag in (tags or "").splitlines() if tag]
    distances = {name: None for name in names}
    return (
        _run_git(repo_dir, "log", "-1", "--format=%ct", "HEAD"),
        _run_git(repo_dir, "rev-parse", "--short=7", "HEAD"),
        distances,
    )


# --- Cache + public API -----------------------------------------------------

_cached_version_info: VersionInfo | None = None


def _reset_version_info_cache() -> None:
    """Test-only cache reset."""
    global _cached_version_info
    _cached_version_info = None


def _stamp_or_none() -> VersionInfo | None:
    """The install stamp's provenance, or None without a valid stamp.

    A malformed stamp (missing/illegal updateMechanism, mispackaged "light"
    payload) raises RuntimeError — the build lane that wrote it must be
    fixed, but a crashing CLI is the wrong failure mode for every uncached
    caller. Degrade to live git / "unknown" and let the authoring lane's own
    tests surface the malformed stamp.
    """
    try:
        return _stamp_version_info()
    except RuntimeError:
        return None


def get_version_info() -> VersionInfo:
    """Return cached provenance from install stamp, git, or unknown."""
    global _cached_version_info
    if _cached_version_info is not None:
        return _cached_version_info

    # 1. Install stamp (packaged builds: Docker, Nix)
    info = _stamp_or_none()

    # 2. Live git (source/dev installs)
    if info is None:
        repo_dir = _resolve_repo_dir()
        if repo_dir is not None:
            info = _git_version_info(repo_dir)

    # 3. Unknown — no stamp, no git
    if info is None:
        info = VersionInfo("unknown", "unknown", None, None, None, "unknown")

    _cached_version_info = info
    return info


def hermes_user_agent(product: str = "hermes-cli") -> str:
    """``<product>/<base version>`` for an outbound request.

    Call it where the request is built, never at module level: a source checkout resolves the
    release from git, so a module-level read made every Hermes start pay that walk whether or not
    it ever sent the request.
    """
    return f"{product}/{get_version_info().base_version}"


def get_code_identity(refresh: bool = False) -> dict:
    """Return the running install's code identity as a flat dict.

    Shape: ``{"sha": full sha | None, "short_sha": str | None, "version":
    base package version | None, "source": str, "commit_date": epoch s | None}`` — what the update
    receipt, runtime inventory, and gateway status stamping consume.
    Backed by :func:`get_version_info` (install stamp first, live git
    second, unknown third), so every consumer shares one resolution
    policy. Returned dicts are fresh copies, never the shared cache.

    ``refresh=True`` drops the per-process cache first — the updater uses
    it to re-read identity after swapping the checkout out from under the
    running process.
    """
    global _cached_version_info
    if refresh:
        _cached_version_info = None
    info = get_version_info()
    return {
        "sha": info.commit,
        "short_sha": info.commit[:8] if info.commit else None,
        "version": info.base_version,
        "source": info.source,
        "commit_date": info.commit_date,
    }


def read_checkout_sha() -> str | None:
    """The running install's commit, re-read now: the stamp's, else ``git rev-parse HEAD``.

    Same answer as ``get_code_identity(refresh=True)["sha"]`` for one git call instead of the
    whole provenance walk (the tag scan alone costs ~0.35 s in a large clone), which the
    pending-restart check on every CLI start was paying just to compare SHAs. Drops the cached
    identity like that refresh does: the checkout may have moved under this process.
    """
    _reset_version_info_cache()
    return installed_commit_sha()


def installed_commit_sha() -> str | None:
    """The commit installed on disk now (:func:`read_checkout_sha`'s answer), keeping the cache.

    For a long-lived process that must report both: :func:`get_code_identity` stays the code it
    booted from, this names what an update has since put on disk.
    """
    stamp = _stamp_or_none()
    if stamp is not None:
        return stamp.commit
    repo_dir = _resolve_repo_dir()
    return _run_git(repo_dir, "rev-parse", "HEAD") if repo_dir is not None else None
