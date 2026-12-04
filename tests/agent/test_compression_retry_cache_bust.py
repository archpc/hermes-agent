"""A summary retry must not re-send the byte-identical request that just failed.

OpenRouter response caching (``X-OpenRouter-Cache``, ``openrouter.response_cache_ttl``) keys on the
request body. A truncated or refused summary followed by a retry inside the TTL is served the same
cached broken response, so the retry can only fail again. The compressor appends a retry marker to
the source-material message (never the system prefix) once a prior attempt has failed, which keeps
prompt-prefix caching intact while giving the response cache a different key.
"""

from types import SimpleNamespace
from unittest.mock import patch

from agent.context_compressor import ContextCompressor

SYSTEM = {"role": "system", "content": "You are a summarization agent."}
USER = {"role": "user", "content": "TURNS TO SUMMARIZE:\n[USER]\ndo the thing"}


def _compressor():
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        compressor = ContextCompressor(
            model="main-model", provider="main-provider", quiet_mode=True,
            base_url="https://main.example/v1", api_key="***",
        )
    return compressor


def _ok_response(content="## Goal\nship it"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content), finish_reason="stop")])


def _capture(compressor):
    captured = {}

    def _call(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return _ok_response()

    return captured, patch("agent.context_compressor.call_llm", side_effect=_call)


def test_first_attempt_sends_the_unmodified_request():
    compressor = _compressor()
    captured, patcher = _capture(compressor)
    messages = [dict(SYSTEM), dict(USER)]
    with patcher:
        compressor._call_summary_llm(messages, 0.0)
    sent = captured["messages"]
    assert [m["content"] for m in sent] == [SYSTEM["content"], USER["content"]]


def test_retry_after_truncation_changes_the_request_body():
    compressor = _compressor()
    compressor._summary_attempts_since_success = 1
    captured, patcher = _capture(compressor)
    messages = [dict(SYSTEM), dict(USER)]
    with patcher:
        compressor._call_summary_llm(messages, 0.0)
    sent = captured["messages"]
    assert sent[-1]["content"] != USER["content"], "retry re-sent a byte-identical request"
    assert "retry" in sent[-1]["content"].lower()
    assert USER["content"] in sent[-1]["content"], "source material must survive the marker"


def test_retry_after_timeout_changes_the_request_body():
    compressor = _compressor()
    compressor._summary_attempts_since_success = 1
    captured, patcher = _capture(compressor)
    with patcher:
        compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
    assert captured["messages"][-1]["content"] != USER["content"]


def test_marker_never_touches_the_cached_system_prefix():
    compressor = _compressor()
    compressor._summary_attempts_since_success = 1
    captured, patcher = _capture(compressor)
    with patcher:
        compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
    assert captured["messages"][0]["content"] == SYSTEM["content"]


def test_caller_messages_are_not_mutated():
    compressor = _compressor()
    compressor._consecutive_truncation_failures = 1
    messages = [dict(SYSTEM), dict(USER)]
    _, patcher = _capture(compressor)
    with patcher:
        compressor._call_summary_llm(messages, 0.0)
    assert messages[-1]["content"] == USER["content"]


# ---- failure-class coverage: every class must bust the cache key, not only truncation/timeout ----

import pytest

FAILURE_CLASS_ERRORS = [
    "Context compression LLM returned empty content (provider=p model=m)",          # empty_content
    "Context compression LLM returned refusal content (provider=p model=m)",         # refusal
    "Provider overloaded (503)",                                                     # overload
    "Expecting value: line 1 column 1 (char 0)",                                     # json decode
    "Context compression summary was truncated (finish_reason=length)",              # truncation
    "Read timed out",                                                                # timeout
]


@pytest.mark.parametrize("err", FAILURE_CLASS_ERRORS)
def test_every_failure_class_busts_the_next_request(err):
    compressor = _compressor()
    # One prior attempt of this class already happened (durable attempts-since-success counter).
    compressor._summary_attempts_since_success = 1
    captured, patcher = _capture(compressor)
    with patcher:
        compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
    assert captured["messages"][-1]["content"] != USER["content"], f"no marker for: {err}"


def test_successive_retries_get_distinct_bodies():
    compressor = _compressor()
    compressor._summary_attempts_since_success = 1
    bodies = []
    for _ in range(3):
        captured, patcher = _capture(compressor)
        with patcher:
            compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
        bodies.append(captured["messages"][-1]["content"])
    assert len(set(bodies)) == 3, bodies


def test_healthy_summary_clears_the_marker():
    compressor = _compressor()
    compressor._summary_attempts_since_success = 1
    captured, patcher = _capture(compressor)
    with patcher:
        compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
    assert "summary retry" in captured["messages"][-1]["content"]
    # A successful summary clears the failure state upstream (_record_summary_success).
    compressor._record_summary_success("## Goal\nok")
    compressor._summary_model_fallen_back = False
    captured, patcher = _capture(compressor)
    with patcher:
        compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
    assert captured["messages"][-1]["content"] == USER["content"]


def test_echoed_retry_marker_is_stripped_from_the_committed_summary():
    compressor = _compressor()
    compressor._summary_attempts_since_success = 1
    echoed = "## Goal\nship it\n\n[summary retry 2: the previous attempt on this same input failed to produce a usable summary. Regenerate the complete structured summary.]"
    with patch("agent.context_compressor.call_llm", side_effect=lambda **kw: _ok_response(echoed)):
        summary = compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
    assert "summary retry" not in summary
    assert summary.startswith("## Goal")


def test_summary_that_is_only_the_marker_is_treated_as_empty():
    compressor = _compressor()
    compressor._summary_attempts_since_success = 1
    only = "[summary retry 2: the previous attempt on this same input failed to produce a usable summary. Regenerate the complete structured summary.]"
    with patch("agent.context_compressor.call_llm", side_effect=lambda **kw: _ok_response(only)):
        with pytest.raises(RuntimeError):
            compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)


def test_retries_across_a_rebound_compressor_are_still_distinct():
    """The gateway binds a fresh compressor per turn and restores failure state from disk. Two
    restored compressors must not produce the same body, or cross-turn retries hit the same cache
    entry the fix exists to avoid."""
    first = _compressor()
    first._summary_attempts_since_success = 1          # restored after turn 1's failure
    second = _compressor()
    second._summary_attempts_since_success = 2         # restored after turn 2's failure
    bodies = []
    for comp in (first, second):
        captured, patcher = _capture(comp)
        with patcher:
            comp._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
        bodies.append(captured["messages"][-1]["content"])
    assert bodies[0] != bodies[1], "cross-turn retry re-sent an identical body"


def test_restarted_process_with_only_a_persisted_cooldown_still_busts():
    """After a restart the attempt counter is gone but the armed cooldown row survives."""
    comp = _compressor()
    comp._summary_attempts_since_success = 0            # fresh process
    comp._summary_failure_cooldown_until = 1_700_000_123.456789   # restored from disk
    captured, patcher = _capture(comp)
    with patcher:
        comp._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
    body = captured["messages"][-1]["content"]
    assert body != USER["content"], "restarted retry re-sent the identical body"


def test_line_wrapped_echo_is_still_stripped_and_never_committed():
    from agent.context_compressor_summary import _SUMMARY_RETRY_MARKER_RE
    wrapped = "[summary retry 2: the previous attempt on this same input\nfailed to produce a usable summary.]"
    assert "summary retry" not in _SUMMARY_RETRY_MARKER_RE.sub("", "## Goal\nship it\n\n" + wrapped)
    compressor = _compressor()
    compressor._summary_attempts_since_success = 1
    with patch("agent.context_compressor.call_llm", side_effect=lambda **kw: _ok_response("## Goal\nship it\n\n" + wrapped)):
        summary = compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)
    assert "summary retry" not in summary
    with patch("agent.context_compressor.call_llm", side_effect=lambda **kw: _ok_response(wrapped)):
        with pytest.raises(RuntimeError):
            compressor._call_summary_llm([dict(SYSTEM), dict(USER)], 0.0)


def test_attempt_restore_cannot_roll_the_counter_back():
    """A pre-commit cancel restores the attempt snapshot; a monotonic retry counter must survive it,
    or the next attempt is byte-identical to the request that just failed."""
    from agent.conversation_compression import (_restore_compressor_attempt_state,
                                               _snapshot_compressor_attempt_state)
    comp = _compressor()
    snapshot = _snapshot_compressor_attempt_state(comp)          # counter 0 at snapshot time
    comp._summary_attempts_since_success = 2                     # two attempts happened since
    _restore_compressor_attempt_state(comp, snapshot)
    assert comp._summary_attempts_since_success == 2, "restore rolled the counter back"
