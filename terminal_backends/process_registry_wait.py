"""How long ``process_manage action=wait`` / ``wait_any`` may block for one call.

Shared by :meth:`ProcessRegistry.wait` / :meth:`ProcessRegistry.wait_any`, which enforce the window,
and by the tool's ``deadline_floor`` declaration, which lets the generic tool deadline clear that
same window instead of cutting the wait short (see ``ToolEntry.deadline_floor``).
"""

import os

#: Actions that park the caller for up to the whole window.
_BLOCKING_ACTIONS = frozenset({"wait", "wait_any"})


def max_wait_timeout() -> int:
    """``TERMINAL_TIMEOUT``: the default wait, and the cap on a requested one."""
    try:
        return int(os.getenv("TERMINAL_TIMEOUT", "180"))
    except (ValueError, TypeError):
        return 180


def process_deadline_floor(args: dict) -> float | None:
    """Only ``wait``/``wait_any`` block; they mirror the registry methods — the requested window
    clamped by ``TERMINAL_TIMEOUT``, or that default when none was requested."""
    if args.get("action") not in _BLOCKING_ACTIONS:
        return None
    max_timeout = float(max_wait_timeout())
    requested = args.get("timeout")
    if requested is None:
        return max_timeout
    try:
        requested = float(requested)
    except (TypeError, ValueError):
        return max_timeout
    return min(requested, max_timeout) if requested > 0 else None
