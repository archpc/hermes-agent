"""Append-only review events for the escalation policy.

Observability, not enforcement. ``/review`` stays a human-triggered command and this module never
routes a model or blocks a tool call. Events land as JSONL under ``$HERMES_HOME/reviews/`` so a
later session can measure coverage, overturn rate and correction burden without a new database.

Event kinds:
  dispatch  — a reviewer was spawned (origin model, reviewer model, trigger, goal excerpt)
  verdict   — the reviewer returned a finding (classification recorded by the caller)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

# Verdict vocabulary the escalation contract recognises.
VERDICTS = (
    "confirmed",          # reviewer reproduced the conclusion
    "material_correction",  # reviewer found a consequential error
    "blocking_defect",    # must be fixed before acting
    "unsupported",        # conclusion not supported by the evidence presented
    "inconclusive",       # review could not decide
    "review_failure",     # reviewer errored / returned nothing usable
)


def reviews_dir() -> Path:
    """Resolve the review log under the CANONICAL Hermes home.

    ``hermes_constants.get_hermes_home()`` honours the per-request profile override the multiplex
    gateway sets, so a review in profile B cannot write its goal/focus excerpts into profile A's
    log. Raw ``HERMES_HOME`` is only a fallback for imports that predate that helper.
    """
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home()) / "reviews"
    except Exception:
        home = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
        return Path(home) / "reviews"


def _events_path() -> Path:
    return reviews_dir() / "review_events.jsonl"


def record_event(kind: str, **fields: Any) -> Optional[Path]:
    """Append one event. Never raises: telemetry must not break a review or a turn."""
    try:
        record = {"ts": round(time.time(), 3), "kind": str(kind)}
        record.update({k: v for k, v in fields.items() if v is not None})
        path = _events_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return path
    except Exception:
        return None


def record_dispatch(*, reviewer_model: str = "", origin_model: str = "", trigger: str = "manual",
                    delegation_id: str = "", session_id: str = "", goal: str = "", focus: str = "") -> Optional[Path]:
    """Record a dispatch. A row without a delegation id is unjoinable, so it is not written."""
    if not str(delegation_id or "").strip():
        return None
    return record_event(
        "dispatch", reviewer_model=reviewer_model or "", origin_model=origin_model or "",
        trigger=trigger, delegation_id=delegation_id, session_id=session_id,
        goal=(goal or "")[:200], focus=(focus or "")[:200],
    )


def record_verdict(*, delegation_id: str, verdict: str, severity: str = "", category: str = "",
                   required_correction: str = "", reviewer_model: str = "") -> Optional[Path]:
    """Record a reviewer finding. ``verdict`` is free text but should come from :data:`VERDICTS`."""
    return record_event(
        "verdict", delegation_id=delegation_id, verdict=verdict, severity=severity,
        category=category, required_correction=(required_correction or "")[:400],
        reviewer_model=reviewer_model,
    )


# --- completion path ---------------------------------------------------------------------------

_FIELD_RE = {
    "verdict": r"^VERDICT:\s*(?P<value>[A-Za-z_]+)$",
    "severity": r"^SEVERITY:\s*(?P<value>[A-Za-z_]+)$",
    "correction": r"^CORRECTION:\s*(?P<value>.+?)$",
}

VERDICT_TRAILER_INSTRUCTIONS = (
    "End your response with exactly these three lines, in this order, with no other text after them:\n"
    "VERDICT: <confirmed|material_correction|blocking_defect|unsupported|inconclusive>\n"
    "SEVERITY: <none|low|medium|high>\n"
    "CORRECTION: <one sentence naming the required fix, or 'none'>"
)


def _parse_trailer(text: str) -> dict:
    """Read the trailer only from the tail of the reply.

    Formatting is normalised first (bold/italic markers, backticks, leading bullets) so a reviewer
    that writes ``**VERDICT:** confirmed`` is understood, and the verdict is only accepted when
    nothing but SEVERITY/CORRECTION lines follow it. Scanning the whole reply would let a reviewer
    that quotes the instruction ("the earlier note that said VERDICT: confirmed") upgrade an
    unfinished review into a confirmation.
    """
    import re as _re

    def _clean(line: str) -> str:
        bare = _re.sub(r"[*`]", "", line).strip()
        return _re.sub(r"^[-\u2022]\s*", "", bare).strip()

    raw = [ln for ln in (text or "").splitlines() if ln.strip()]
    out: dict = {}
    for idx in range(len(raw) - 1, max(len(raw) - 7, -1), -1):
        line = _clean(raw[idx])
        match = _re.match(_FIELD_RE["verdict"], line, _re.IGNORECASE)
        if not match:
            continue
        following = [_clean(ln) for ln in raw[idx + 1:]]
        if all(_re.match(_FIELD_RE["severity"], ln, _re.IGNORECASE)
               or _re.match(_FIELD_RE["correction"], ln, _re.IGNORECASE) for ln in following):
            value = match.group("value").strip().lower()
            out["verdict"] = value if value in VERDICTS else ""
            for ln in following:
                for key in ("severity", "correction"):
                    found = _re.match(_FIELD_RE[key], ln, _re.IGNORECASE)
                    if found:
                        out[key] = found.group("value").strip()
        break
    return out


def _records_of_kind(kind: str) -> list:
    try:
        path = _events_path()
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if evt.get("kind") == kind:
                out.append(evt)
        return out
    except Exception:
        return []


def _dispatches() -> dict:
    """delegation_id -> dispatch event, read from the same append-only log."""
    try:
        path = _events_path()
        if not path.exists():
            return {}
        found = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if evt.get("kind") == "dispatch" and evt.get("delegation_id"):
                found[str(evt["delegation_id"])] = evt
        return found
    except Exception:
        return {}


def on_review_completion(delegation_id: str, results: list, completed_at: Optional[float] = None) -> Optional[str]:
    """Record the real outcome of a review and return a line to append to its delivery notice.

    Called from the delegation completion path, so it fires on actual delivery rather than on
    dispatch. Returns None when this delegation was not a review (nothing recorded, nothing added).
    """
    try:
        # Only a NON-failure verdict is final. An early review_failure (batch error, empty result) must
        # not suppress a later real delivery, which is how a true verdict would go missing.
        existing = {(str(v.get("delegation_id")), v.get("task_index"))
                    for v in _records_of_kind("verdict")
                    if str(v.get("verdict")) != "review_failure"}
        dispatch = _dispatches().get(str(delegation_id))
        if not dispatch:
            return None
        reviewer = str(dispatch.get("reviewer_model") or "")
        started = dispatch.get("ts")
        lines: list = []
        if not results:
            latency = round(completed_at - started, 1) if isinstance(started, (int, float)) and isinstance(completed_at, (int, float)) else None
            record_event("verdict", delegation_id=str(delegation_id), task_index=0, reviewer_model=reviewer,
                         verdict="review_failure", reason="batch produced no task results", latency_seconds=latency)
            return "Review verdict: review_failure (the review unit produced no results). This is NOT evidence of correctness."
        for r in results or []:
            task_index = (r or {}).get("task_index", 0)
            if (str(delegation_id), task_index) in existing:
                continue  # this unit's outcome is already recorded (reformat/requeue/redelivery)
            status = str((r or {}).get("status") or "")
            truncated = bool((r or {}).get("truncated")) or str((r or {}).get("exit_reason") or "") == "max_iterations"
            summary = str((r or {}).get("summary") or "")
            parsed = _parse_trailer(summary) if status in {"completed", "completed_empty", "done"} else {}
            if status not in {"completed", "completed_empty", "done"}:
                verdict, reason = "review_failure", f"reviewer did not complete (status={status or 'unknown'})"
            elif truncated:
                verdict, reason = "inconclusive", "reviewer hit max_iterations; the finding is incomplete"
            elif not parsed.get("verdict"):
                verdict, reason = "inconclusive", "reviewer returned no machine-readable VERDICT line"
            else:
                verdict, reason = parsed["verdict"], ""
            latency = round(completed_at - started, 1) if isinstance(started, (int, float)) and isinstance(completed_at, (int, float)) else None
            record_event(
                "verdict", delegation_id=delegation_id, task_index=task_index,
                reviewer_model=reviewer, verdict=verdict,
                severity=parsed.get("severity", ""), category=status, reason=reason,
                required_correction=parsed.get("correction", ""), latency_seconds=latency,
            )
            if verdict in {"material_correction", "blocking_defect"}:
                lines.append(
                    f"Review verdict: {verdict}. Apply the correction, then record its status:\n"
                    f"  python3 ~/.hermes/artifacts/hermes-reliability/tools/review_metrics.py "
                    f"--record-correction {delegation_id} --status applied|verified|rejected"
                )
            elif verdict == "confirmed":
                lines.append("Review verdict: confirmed — the reviewer reproduced the conclusion. "
                             "Recorded; no correction required.")
            elif verdict == "unsupported":
                lines.append(
                    "Review verdict: unsupported — the conclusion is not supported by the evidence presented.\n"
                    "  Do not act on it as established; supply the missing evidence or redo the work. "
                    "Record the outcome with the same command once resolved.")
            elif verdict in {"inconclusive", "review_failure"}:
                lines.append(f"Review verdict: {verdict} ({reason}). This review is NOT evidence of correctness.")
        return "\n".join(lines) or None
    except Exception:
        return None


def record_correction(delegation_id: str, *, status: str, note: str = "") -> Optional[Path]:
    """Record what happened to a review-required correction: applied, verified, or rejected."""
    if status not in {"applied", "verified", "rejected"}:
        status = "unrecorded"
    return record_event("correction", delegation_id=delegation_id, status=status, note=(note or "")[:300])
