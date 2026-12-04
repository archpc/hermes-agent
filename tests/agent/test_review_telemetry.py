"""Review telemetry: append-only events, never enforcement, never fatal."""

import json
from types import SimpleNamespace

from agent import review_telemetry


def _events(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path / "reviews" / "review_events.jsonl"


def test_dispatch_event_records_models_and_trigger(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    written = review_telemetry.record_dispatch(
        reviewer_model="openai/gpt-6.2-sol", origin_model="deepseek/deepseek-v4.1-flash-1017",
        trigger="review_command", delegation_id="deleg_abc", session_id="20261123_100000_x",
        goal="Review: firmware root cause", focus="check the checksum claim",
    )
    assert written == path
    line = json.loads(path.read_text().strip())
    assert line["kind"] == "dispatch"
    assert line["reviewer_model"] == "openai/gpt-6.2-sol"
    assert line["origin_model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert line["delegation_id"] == "deleg_abc"
    assert line["trigger"] == "review_command"
    assert isinstance(line["ts"], float)


def test_verdict_event_uses_the_documented_vocabulary(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_verdict(delegation_id="deleg_abc", verdict="material_correction",
                                    severity="high", category="arithmetic",
                                    required_correction="recompute cache leg")
    line = json.loads(path.read_text().strip())
    assert line["kind"] == "verdict"
    assert line["verdict"] in review_telemetry.VERDICTS
    assert line["severity"] == "high"


def test_events_append_rather_than_replace(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="a")
    review_telemetry.record_dispatch(delegation_id="b")
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert [x["delegation_id"] for x in lines] == ["a", "b"]


def test_recorder_swallows_unwritable_path(monkeypatch, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    monkeypatch.setattr(review_telemetry, "_events_path", lambda: blocker / "review_events.jsonl")
    assert review_telemetry.record_dispatch(delegation_id="x") is None


def test_start_review_records_a_dispatch_event(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    from agent import review_engine

    monkeypatch.setattr(review_engine, "snapshot_recent_messages", lambda messages: [{"role": "user", "text": "hi"}])
    monkeypatch.setattr(review_engine, "build_review_task", lambda *a, **k: ("Review: x", "context"))
    monkeypatch.setattr(review_engine, "collect_parent_loaded_skills", lambda *a, **k: [])
    monkeypatch.setattr(review_engine, "_load_review_credentials_cfg",
                        lambda: {"provider": "openrouter", "model": "openai/gpt-6.2-sol"})

    import agent.subagents.spawn as dt
    monkeypatch.setattr(dt, "delegate_task",
                        lambda **kw: json.dumps({"status": "dispatched", "delegation_id": "deleg_xyz"}))
    parent = SimpleNamespace(model="deepseek/deepseek-v4.1-flash-1017", session_id="sess-1")

    result = review_engine.start_review(parent, [{"role": "user", "content": "hi"}], "focus here")
    assert result["delegation_id"] == "deleg_xyz"
    line = json.loads(path.read_text().strip())
    assert line["delegation_id"] == "deleg_xyz"
    assert line["reviewer_model"] == "openai/gpt-6.2-sol"
    assert line["origin_model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert line["session_id"] == "sess-1"


# ---- review lifecycle: dispatch -> real completion -> verdict -> correction --------------------

TRAILER = "Findings blah.\n\nVERDICT: material_correction\nSEVERITY: high\nCORRECTION: recompute the cache leg."


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_completion_records_verdict_with_latency(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(reviewer_model="openai/gpt-6.2-sol", delegation_id="deleg_r1")
    dispatch_ts = _lines(path)[-1]["ts"]
    note = review_telemetry.on_review_completion(
        "deleg_r1", [{"status": "completed", "summary": TRAILER}], completed_at=dispatch_ts + 12.5)
    verdict = [e for e in _lines(path) if e["kind"] == "verdict"][-1]
    assert verdict["verdict"] == "material_correction"
    assert verdict["severity"] == "high"
    assert verdict["required_correction"].startswith("recompute")
    assert verdict["latency_seconds"] == 12.5
    assert note and "--record-correction" in note


def test_failed_review_is_recorded_as_review_failure(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_r2")
    note = review_telemetry.on_review_completion("deleg_r2", [{"status": "failed", "summary": "boom"}])
    verdict = [e for e in _lines(path) if e["kind"] == "verdict"][-1]
    assert verdict["verdict"] == "review_failure"
    assert "NOT evidence" in (note or "")


def test_missing_trailer_is_inconclusive_not_confirmed(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_r3")
    note = review_telemetry.on_review_completion("deleg_r3", [{"status": "completed", "summary": "looks fine to me"}])
    verdict = [e for e in _lines(path) if e["kind"] == "verdict"][-1]
    assert verdict["verdict"] == "inconclusive"
    assert "NOT evidence" in (note or "")


def test_unrelated_delegation_records_nothing(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    before = len(_lines(path))
    note = review_telemetry.on_review_completion("deleg_other", [{"status": "completed", "summary": TRAILER}])
    assert note is None
    assert len(_lines(path)) == before


def test_empty_results_record_review_failure(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_r4")
    review_telemetry.on_review_completion("deleg_r4", [])
    verdict = [e for e in _lines(path) if e["kind"] == "verdict"][-1]
    assert verdict["verdict"] == "review_failure"


def test_correction_status_is_recorded(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_correction("deleg_r1", status="verified", note="recomputed, delta confirmed")
    evt = _lines(path)[-1]
    assert evt["kind"] == "correction" and evt["status"] == "verified"


def test_delivery_notice_carries_the_verdict_and_correction_reminder(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(reviewer_model="openai/gpt-6.2-sol", delegation_id="deleg_r5")
    from agent.completion_notices.rendering import _format_batch_delegation

    evt = {"results": [{"task_index": 0, "status": "completed", "summary": TRAILER, "duration_seconds": 9}],
           "goals": ["Review: the fix"], "total_duration_seconds": 9}
    text = _format_batch_delegation(evt, "deleg_r5", completed_at=_lines(path)[0]["ts"] + 9)
    assert "Review verdict: material_correction" in text
    assert "--record-correction" in text
    assert [e for e in _lines(path) if e["kind"] == "verdict"][-1]["verdict"] == "material_correction"


def test_delivery_notice_is_unchanged_for_a_plain_delegation(monkeypatch, tmp_path):
    _events(monkeypatch, tmp_path)
    from agent.completion_notices.rendering import _format_batch_delegation

    evt = {"results": [{"task_index": 0, "status": "completed", "summary": "did the thing", "duration_seconds": 3}],
           "goals": ["do the thing"], "total_duration_seconds": 3}
    text = _format_batch_delegation(evt, "deleg_plain", completed_at=1.0)
    assert "Review verdict" not in text


# ---- reviewer-found defects: canonical home + fail-safe wiring -------------------------------

def test_reviews_dir_follows_the_canonical_hermes_home(monkeypatch, tmp_path):
    import hermes_constants
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "wrong-home"))
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: str(tmp_path / "profile-b"))
    assert review_telemetry.reviews_dir() == tmp_path / "profile-b" / "reviews"


def test_start_review_survives_a_broken_telemetry_recorder(monkeypatch, tmp_path):
    _events(monkeypatch, tmp_path)
    from agent import review_engine

    monkeypatch.setattr(review_engine, "snapshot_recent_messages", lambda messages: [{"role": "user", "text": "hi"}])
    monkeypatch.setattr(review_engine, "build_review_task", lambda *a, **k: ("Review: x", "context"))
    monkeypatch.setattr(review_engine, "collect_parent_loaded_skills", lambda *a, **k: [])
    monkeypatch.setattr(review_engine, "_load_review_credentials_cfg", lambda: None)
    monkeypatch.setattr(review_telemetry, "record_dispatch", lambda **kw: (_ for _ in ()).throw(OSError("disk full")))

    import agent.subagents.spawn as dt
    monkeypatch.setattr(dt, "delegate_task",
                        lambda **kw: json.dumps({"status": "dispatched", "delegation_id": "deleg_keep"}))
    parent = SimpleNamespace(model="m", session_id="s")
    result = review_engine.start_review(parent, [{"role": "user", "content": "hi"}], "")
    assert result["delegation_id"] == "deleg_keep", "telemetry failure must not lose the reviewer handle"


def test_reviewer_briefing_requires_the_machine_readable_trailer():
    from agent import review_engine
    _goal, context = review_engine.build_review_task([{"role": "user", "text": "hi"}], "")
    assert "VERDICT:" in context and "SEVERITY:" in context and "CORRECTION:" in context
    assert review_engine._TRAILER_FALLBACK == review_telemetry.VERDICT_TRAILER_INSTRUCTIONS


# ---- reviewer-round-2 defects -----------------------------------------------------------------

import pytest

ECHO_VARIANTS = [
    "[summary retry 2: the previous attempt on this same input failed to produce a usable summary. Regenerate the complete structured summary.]",
    "[Summary retry 2: the previous attempt on this same input failed to produce a usable summary. Regenerate the complete structured summary.]",
    "[ summary retry 12-1700000060 :  previous attempt failed ]",
    "  [summary retry 3: regenerate the complete structured summary.]",
]


def test_echoed_retry_markers_are_stripped_across_casing_and_spacing():
    from agent.context_compressor_summary import _SUMMARY_RETRY_MARKER_RE
    for variant in ECHO_VARIANTS:
        assert _SUMMARY_RETRY_MARKER_RE.sub("", "## Goal\nok\n" + variant).strip() == "## Goal\nok", variant


def test_second_format_does_not_duplicate_the_verdict(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_dup")
    from agent.completion_notices.rendering import _format_batch_delegation
    evt = {"results": [{"task_index": 0, "status": "completed", "summary": TRAILER}],
           "goals": ["Review: x"], "total_duration_seconds": 4}
    _format_batch_delegation(evt, "deleg_dup", completed_at=2.0)
    _format_batch_delegation(evt, "deleg_dup", completed_at=2.5)   # redelivery/requeue
    verdicts = [e for e in _lines(path) if e["kind"] == "verdict"]
    assert len(verdicts) == 1, verdicts


def test_quoted_verdict_in_an_unfinished_review_is_not_a_confirmation(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_quote")
    text = "The earlier note that said\nVERDICT: confirmed\nbut I could not finish the review."
    review_telemetry.on_review_completion("deleg_quote", [{"status": "completed", "summary": text}])
    verdict = [e for e in _lines(path) if e["kind"] == "verdict"][-1]
    assert verdict["verdict"] == "inconclusive"


@pytest.mark.parametrize("line,expected", [
    ("**VERDICT:** blocking_defect", "blocking_defect"),
    ("- VERDICT: material_correction", "material_correction"),
    ("VERDICT: confirmed", "confirmed"),
])
def test_trailer_tolerates_list_and_bold_formatting(monkeypatch, tmp_path, line, expected):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_fmt")
    review_telemetry.on_review_completion("deleg_fmt", [{"status": "completed", "summary": "findings\n" + line}])
    assert [e for e in _lines(path) if e["kind"] == "verdict"][-1]["verdict"] == expected


def test_dispatch_without_a_delegation_id_is_not_written(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    assert review_telemetry.record_dispatch(delegation_id="") is None
    assert not path.exists() or path.read_text() == ""


def test_non_review_batch_does_not_touch_the_review_log(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_plain2")
    from agent.completion_notices.rendering import _format_batch_delegation
    evt = {"results": [{"task_index": 0, "status": "completed", "summary": "TRAILER " + TRAILER}],
           "goals": ["do the thing"], "total_duration_seconds": 2}
    text = _format_batch_delegation(evt, "deleg_plain2", completed_at=1.0)
    assert "Review verdict" not in text
    assert not [e for e in _lines(path) if e["kind"] == "verdict"]


def test_unsupported_verdict_surfaces_in_the_notice(monkeypatch, tmp_path):
    _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_unsup")
    note = review_telemetry.on_review_completion(
        "deleg_unsup", [{"status": "completed",
                         "summary": "x\nVERDICT: unsupported\nSEVERITY: medium\nCORRECTION: supply evidence."}])
    assert note and "unsupported" in note
    assert "not supported by the evidence" in note


# ---- gateway-round defects ----------------------------------------------------------------

def test_bare_review_goal_still_carries_the_prefix():
    from agent.review_engine import build_review_task
    goal, _context = build_review_task([{"role": "user", "text": "hi"}], "")
    assert goal.startswith("Review:"), goal


def test_truncated_reviewer_is_inconclusive_not_confirmed(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_trunc")
    review_telemetry.on_review_completion("deleg_trunc", [{
        "task_index": 0, "status": "completed", "truncated": True,
        "summary": "partial\nVERDICT: confirmed\nSEVERITY: none\nCORRECTION: none"}])
    assert [e for e in _lines(path) if e["kind"] == "verdict"][-1]["verdict"] == "inconclusive"


def test_two_tasks_in_one_delegation_are_recorded_separately(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_two")
    review_telemetry.on_review_completion("deleg_two", [
        {"task_index": 0, "status": "completed", "summary": "a\nVERDICT: confirmed\nSEVERITY: none\nCORRECTION: none"},
        {"task_index": 1, "status": "completed", "summary": "b\nVERDICT: blocking_defect\nSEVERITY: high\nCORRECTION: fix it"},
    ])
    verdicts = {e["task_index"]: e["verdict"] for e in _lines(path) if e["kind"] == "verdict"}
    assert verdicts == {0: "confirmed", 1: "blocking_defect"}


def test_early_failure_does_not_suppress_a_later_real_verdict(monkeypatch, tmp_path):
    path = _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_late")
    review_telemetry.on_review_completion("deleg_late", [])                       # batch error
    review_telemetry.on_review_completion("deleg_late", [{
        "task_index": 0, "status": "completed",
        "summary": "ok\nVERDICT: material_correction\nSEVERITY: high\nCORRECTION: fix"}])
    verdicts = [e["verdict"] for e in _lines(path) if e["kind"] == "verdict"]
    assert "material_correction" in verdicts, verdicts


def test_confirmed_verdict_says_so_in_the_notice(monkeypatch, tmp_path):
    _events(monkeypatch, tmp_path)
    review_telemetry.record_dispatch(delegation_id="deleg_conf")
    note = review_telemetry.on_review_completion("deleg_conf", [{
        "task_index": 0, "status": "completed",
        "summary": "ok\nVERDICT: confirmed\nSEVERITY: none\nCORRECTION: none"}])
    assert note and "confirmed" in note
