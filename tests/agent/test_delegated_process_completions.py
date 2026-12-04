"""A delegated child gets its own background-process completions, intra-turn and exactly once.

The child never has a gateway watcher (its notices must not land in the parent's conversation), so
``agent.tool_executor._append_owned_process_completions`` drains its own queue after each tool
batch and emits one legal ``role:"user"`` control frame — the reason a child no longer has to
``sleep``/``poll`` for a long command.
"""

import json
from types import SimpleNamespace

import pytest

import terminal_backends.process_registry as pr_module
import tools.terminal_tool_background as background
from agent.delegation_context import delegated_child_context
from tools import context as interrupt
from terminal_backends.process_registry import ProcessRegistry, ProcessSession
from tools.terminal_tool_background import spawn_background_process


def _completion_event(sid: str, owner: str = "sa-child") -> dict:
    return {"type": "completion", "session_id": sid, "session_key": "", "task_id": owner,
            "owner_task_id": owner, "command": "pytest -q", "exit_code": 0,
            "completion_reason": "exited", "termination_source": "", "output": "12 passed\n"}


@pytest.fixture
def registry(monkeypatch):
    reg = ProcessRegistry()
    monkeypatch.setattr(reg, "_write_checkpoint", lambda *_a, **_k: None)
    monkeypatch.setattr(pr_module, "process_registry", reg)
    try:
        yield reg
    finally:
        with interrupt._lock:
            interrupt._interrupted_threads.clear()
            interrupt._yield_threads.clear()
            interrupt._wake_events.clear()


def _exited_session(registry, sid="proc_child_done", owner="sa-child") -> ProcessSession:
    session = ProcessSession(id=sid, command="pytest -q", task_id=owner, owner_task_id=owner,
                             notify_on_complete=True)
    session.append_output("12 passed\n")
    session.mark_exited(0)
    registry._finished[session.id] = session
    return session


def _messages() -> list:
    return [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}]


def _agent(owners=("sa-child",)) -> SimpleNamespace:
    return SimpleNamespace(_process_owner_task_ids=set(owners))


# ── the intra-turn drain ────────────────────────────────────────────────────────────

def test_delegated_child_receives_one_consolidated_user_row(registry):
    from agent.tool_executor import _append_owned_process_completions

    _exited_session(registry)
    registry.completion_queue.put(_completion_event("proc_child_done"))
    messages = _messages()

    with delegated_child_context():
        _append_owned_process_completions(_agent(), messages, 1)

    assert len(messages) == 3
    row = messages[-1]
    assert row["role"] == "user"
    assert row["content"].startswith("[IMPORTANT: Background process proc_child_done completed")
    assert "12 passed" in row["content"]
    assert registry.is_completion_consumed("proc_child_done")


def test_second_batch_appends_nothing(registry):
    from agent.tool_executor import _append_owned_process_completions

    _exited_session(registry)
    registry.completion_queue.put(_completion_event("proc_child_done"))
    messages = _messages()

    with delegated_child_context():
        _append_owned_process_completions(_agent(), messages, 1)
        _append_owned_process_completions(_agent(), messages, 1)

    assert [message["role"] for message in messages].count("user") == 1


def test_a_parent_agent_gets_no_row(registry):
    from agent.tool_executor import _append_owned_process_completions

    _exited_session(registry, owner="parent-task")
    registry.completion_queue.put(_completion_event("proc_child_done", owner="parent-task"))
    messages = _messages()

    _append_owned_process_completions(_agent(("parent-task",)), messages, 1)

    assert len(messages) == 2, "a non-delegated caller must not receive a drained completion"
    assert registry.completion_queue.qsize() == 1


def test_no_row_without_a_tool_tail(registry):
    from agent.tool_executor import _append_owned_process_completions

    _exited_session(registry)
    registry.completion_queue.put(_completion_event("proc_child_done"))
    messages = [{"role": "user", "content": "hello"}]

    with delegated_child_context():
        _append_owned_process_completions(_agent(), messages, 1)

    assert len(messages) == 1, "the frame must never be appended to a non-tool tail"
    assert not registry.is_completion_consumed("proc_child_done"), "skipped delivery must not consume completion"
    assert registry.completion_queue.qsize() == 1, "skipped delivery must preserve queued completion"


def test_steer_on_same_batch_defers_without_dropping_completion(registry):
    """R1 regression: /steer appending a user row on a 1-tool batch must not drop a queued completion."""
    from agent.tool_executor import _append_owned_process_completions

    _exited_session(registry)
    registry.completion_queue.put(_completion_event("proc_child_done"))
    messages = _messages()
    # Simulate _apply_pending_steer_to_tool_results appending a standalone user steer row.
    messages.append({"role": "user", "content": "[OUT-OF-BAND USER MESSAGE] pivot [/OUT-OF-BAND USER MESSAGE]"})

    with delegated_child_context():
        _append_owned_process_completions(_agent(), messages, 1)

    assert len(messages) == 3, "must not append a second consecutive user row after /steer"
    assert not registry.is_completion_consumed("proc_child_done"), "completion must remain unconsumed"
    assert registry.completion_queue.qsize() == 1, "completion must remain queued for the next batch"

    # Next tool batch delivers the deferred completion cleanly and marks it consumed once.
    messages.extend([
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c2"}]},
        {"role": "tool", "tool_call_id": "c2", "content": "ok2"},
    ])
    with delegated_child_context():
        _append_owned_process_completions(_agent(), messages, 1)

    assert len(messages) == 6
    assert messages[-1]["role"] == "user"
    assert "proc_child_done" in messages[-1]["content"]
    assert registry.is_completion_consumed("proc_child_done")
    assert registry.completion_queue.qsize() == 0


def test_no_row_without_owner_ids(registry):
    from agent.tool_executor import _append_owned_process_completions

    _exited_session(registry)
    registry.completion_queue.put(_completion_event("proc_child_done"))
    messages = _messages()

    with delegated_child_context():
        _append_owned_process_completions(_agent(()), messages, 1)

    assert len(messages) == 2


# ── the spawn contract for delegated children ───────────────────────────────────────

def test_delegated_spawn_keeps_notify_and_skips_the_gateway_watcher(monkeypatch):
    """``notify_on_complete`` stays True (the child drains it itself); no gateway watcher is armed,
    because that would deliver the notice into the PARENT's conversation."""
    session = ProcessSession(id="proc_subagent", command="pytest -q", task_id="sa-child",
                             owner_task_id="sa-child")
    monkeypatch.setattr(background, "_spawn", lambda *_a, **_k: session)
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    from gateway import session_context
    from terminal_backends import hosted_scope as sandbox_scope
    monkeypatch.setattr(session_context, "async_delivery_supported", lambda *a, **k: True)
    monkeypatch.setattr(sandbox_scope, "hosted_scope", lambda *a, **k: None)
    armed = []
    monkeypatch.setattr(background, "_register_completion_watcher",
                        lambda reg, proc, key: armed.append(proc.id))

    with delegated_child_context():
        result = json.loads(spawn_background_process(
            command="pytest -q", env=SimpleNamespace(env={}, host_cwd=None), env_type="docker",
            effective_task_id="sa-child", task_id="sa-child", session_key="", workdir=None,
            cwd="/tmp", effective_pty=False, notify_on_complete=True, watch_patterns=None,
            approval_note=None, pty_disabled_reason=None,
        ))

    assert result["notify_on_complete"] is True
    assert session.notify_on_complete is True
    note = result["subagent_note"]
    assert "delivered to YOU" in note and "wait_any" in note and "handoff" in note
    assert armed == [], "a delegated child must not arm a gateway completion watcher"


def test_parent_spawn_still_arms_the_watcher(monkeypatch):
    session = ProcessSession(id="proc_parent", command="pytest -q", task_id="parent-task",
                             owner_task_id="parent-task")
    monkeypatch.setattr(background, "_spawn", lambda *_a, **_k: session)
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    from gateway import session_context
    from terminal_backends import hosted_scope as sandbox_scope
    monkeypatch.setattr(session_context, "async_delivery_supported", lambda *a, **k: True)
    monkeypatch.setattr(sandbox_scope, "hosted_scope", lambda *a, **k: None)
    armed = []
    monkeypatch.setattr(background, "_register_completion_watcher",
                        lambda reg, proc, key: armed.append(proc.id))

    result = json.loads(spawn_background_process(
        command="pytest -q", env=SimpleNamespace(env={}, host_cwd=None), env_type="docker",
        effective_task_id="parent-task", task_id="parent-task", session_key="", workdir=None,
        cwd="/tmp", effective_pty=False, notify_on_complete=True, watch_patterns=None,
        approval_note=None, pty_disabled_reason=None,
    ))

    assert result["notify_on_complete"] is True and "subagent_note" not in result
    assert armed == ["proc_parent"]
