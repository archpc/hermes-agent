"""Deterministic regression tests for unified durable subagent ownership across both gateway
implementations, including parent eviction/rebuild, cross-profile denial, and honest state reporting."""

from __future__ import annotations

import asyncio
import threading
import weakref
from types import SimpleNamespace

import pytest


def _make_canonical_env(tmp_path, *, cached_agent):
    """Build minimal in-process canonical gateway authority + connection harness for session_ancillary."""
    from persistence_assembly import open_persistence, profile_scope
    from gateway.session_ancillary import subagent_control, read as ancillary_read

    home_a = tmp_path / "profile-a"
    home_b = tmp_path / "profile-b"
    home_a.mkdir()
    home_b.mkdir()
    store_a = open_persistence(profile_scope(home=home_a))
    store_b = open_persistence(profile_scope(home=home_b))

    route = "agent:main:local:dm:conv-1"
    session_store = SimpleNamespace(
        _lock=threading.Lock(),
        _entries={route: SimpleNamespace(session_id="conv-1")},
    )
    live = SimpleNamespace(
        route=route,
        source=None,  # history/direct id mount -> physical_target returns ref.session_id
        event_stream=SimpleNamespace(lock=threading.Lock()),
    )
    authority = SimpleNamespace(
        sessions={"conv-1": live},
        persistence=store_a,
        runner=SimpleNamespace(session_store=session_store),
        agent=lambda ref: cached_agent,
        authorize=lambda actor, ref, capability: None,
    )
    connection = SimpleNamespace(
        authority=authority,
        actor=SimpleNamespace(capabilities={"session:read", "session:control"}),
    )
    ref = SimpleNamespace(session_id="conv-1", profile=None)
    return store_a, store_b, connection, ref, subagent_control, ancillary_read


def test_canonical_gateway_controls_survive_parent_eviction_and_deny_cross_profile(tmp_path):
    """After parent agent eviction (authority.agent(ref) is None), canonical gateway subagent.list,
    subagent.interrupt, subagent.steer, and subagent.tail must all resolve the live owned child,
    while denying foreign sessions and cross-profile stores with identical session_id."""
    from agent.subagents.registry import _register_subagent, _unregister_subagent

    store_a, store_b, conn, ref, subagent_control, ancillary_read = _make_canonical_env(
        tmp_path, cached_agent=None,  # parent agent evicted (e.g., by content_policy_blocked cleanup)
    )
    tail_file = tmp_path / "child.log"
    tail_file.write_text("live child transcript output", encoding="utf-8")

    class OldParent:
        pass

    evicted_parent = OldParent()
    evicted_parent.session_id = "conv-1"
    evicted_parent._session_db = store_a

    steered, stopped = [], []
    owned_child = SimpleNamespace(
        _delegate_parent_ref=weakref.ref(evicted_parent),
        _session_db=store_a,
        _live_transcript_path=str(tail_file),
        session_id="child-sess-1",
        steer=lambda text: steered.append(text) or True,
        hard_interrupt=lambda reason: stopped.append(reason) or True,
    )
    cross_profile_child = SimpleNamespace(
        _delegate_parent_ref=weakref.ref(evicted_parent),
        _session_db=store_b,  # DIFFERENT profile store, SAME owner_agent_session_id!
        _live_transcript_path=str(tail_file),
        session_id="child-sess-b",
        steer=lambda text: steered.append("CROSS:" + text) or True,
        hard_interrupt=lambda reason: stopped.append("CROSS:" + reason) or True,
    )
    foreign_conv_child = SimpleNamespace(
        _delegate_parent_ref=weakref.ref(evicted_parent),
        _session_db=store_a,
        _live_transcript_path=str(tail_file),
        session_id="child-sess-foreign",
        steer=lambda text: steered.append("FOREIGN:" + text) or True,
        hard_interrupt=lambda reason: stopped.append("FOREIGN:" + reason) or True,
    )

    _register_subagent({"subagent_id": "sa-owned", "agent": owned_child, "owner_agent_session_id": "conv-1"})
    _register_subagent({"subagent_id": "sa-xprof", "agent": cross_profile_child, "owner_agent_session_id": "conv-1"})
    _register_subagent({"subagent_id": "sa-foreign", "agent": foreign_conv_child, "owner_agent_session_id": "conv-2"})

    async def _run():
        # list sees only sa-owned
        listed = await ancillary_read(conn, ref, {"session_id": "conv-1"}, kind="subagents")
        assert [r["subagent_id"] for r in listed["subagents"]] == ["sa-owned"]

        # tail succeeds for sa-owned, denied for cross-profile and foreign
        tail_ok = await ancillary_read(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-owned"}, kind="tail")
        assert tail_ok["available"] is True and "live child transcript" in tail_ok["text"]
        assert (await ancillary_read(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-xprof"}, kind="tail"))["available"] is False
        assert (await ancillary_read(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-foreign"}, kind="tail"))["available"] is False

        # steer succeeds for sa-owned, denied for cross-profile and foreign without oracle leak
        st_ok = await subagent_control(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-owned", "text": "pivot"}, steer=True)
        assert st_ok["status"] == "queued" and st_ok["reason"] == "queued"
        st_xp = await subagent_control(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-xprof", "text": "bad"}, steer=True)
        assert st_xp["status"] == "rejected" and st_xp["reason"] == "not_owned_or_inactive"
        st_fg = await subagent_control(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-foreign", "text": "bad"}, steer=True)
        assert st_fg["status"] == "rejected" and st_fg["reason"] == "not_owned_or_inactive"

        # interrupt succeeds for sa-owned, denied for cross-profile and foreign
        int_ok = await subagent_control(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-owned"}, steer=False)
        assert int_ok["found"] is True and int_ok["reason"] == "interrupted"
        int_xp = await subagent_control(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-xprof"}, steer=False)
        assert int_xp["found"] is False and int_xp["reason"] == "not_owned_or_inactive"
        int_fg = await subagent_control(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-foreign"}, steer=False)
        assert int_fg["found"] is False and int_fg["reason"] == "not_owned_or_inactive"

        # Once sa-owned finishes and moves to _recent_subagents, interrupt reports already_finished
        _unregister_subagent("sa-owned", agent=owned_child)
        int_done = await subagent_control(conn, ref, {"session_id": "conv-1", "subagent_id": "sa-owned"}, steer=False)
        assert int_done["found"] is False and int_done["reason"] == "already_finished"

    try:
        asyncio.run(_run())
        assert steered == ["pivot"]
        assert len(stopped) == 1 and "sa-owned" in stopped[0]
    finally:
        for sid in ("sa-owned", "sa-xprof", "sa-foreign"):
            _unregister_subagent(sid)
        store_a.close()
        store_b.close()


def test_standalone_tui_gateway_controls_survive_parent_rebuild_and_deny_cross_profile(tmp_path, monkeypatch):
    """Standalone tui_gateway subagent.list / interrupt / steer / tail resolve lineage-owned
    children across parent rebuild / UI session remint, while denying cross-profile stores."""
    from persistence_assembly import open_persistence, profile_scope
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _unregister_subagent
    from tui_gateway import server

    home_a = tmp_path / "tui-a"
    home_b = tmp_path / "tui-b"
    home_a.mkdir()
    home_b.mkdir()
    store_a = open_persistence(profile_scope(home=home_a))
    store_b = open_persistence(profile_scope(home=home_b))
    tail_file = tmp_path / "tui-child.log"
    tail_file.write_text("tui live tail", encoding="utf-8")

    transport = SimpleNamespace(write=lambda frame: True)
    foreign_transport = SimpleNamespace(write=lambda frame: True)

    old_parent = SimpleNamespace(session_id="conv-tui", _session_db=store_a, persistence=store_a)
    rebuilt_parent_a = SimpleNamespace(session_id="conv-tui", _session_db=store_a, persistence=store_a)
    rebuilt_parent_b = SimpleNamespace(session_id="conv-tui", _session_db=store_b, persistence=store_b)

    old_owner = {"session_key": "conv-tui", "history": [], "transport": transport, "agent": old_parent}
    new_owner_a = {"session_key": "conv-tui", "history": [], "transport": transport, "agent": rebuilt_parent_a}
    new_owner_b = {"session_key": "conv-tui", "history": [], "transport": transport, "agent": rebuilt_parent_b}

    steered, stopped = [], []
    child = SimpleNamespace(
        _subagent_id="sa-tui-1",
        _delegate_depth=1,
        _session_db=store_a,
        persistence=store_a,
        _live_transcript_path=str(tail_file),
        model="test",
        steer=lambda text: steered.append(text) or True,
        hard_interrupt=lambda msg: stopped.append(msg) or True,
    )
    _register_child(child, old_parent, "tui task", owner_session_id="ui-old",
                    owner_transport=transport, owner_session_record=old_owner)

    monkeypatch.setattr(server, "_sessions", {"ui-new-a": new_owner_a, "ui-new-b": new_owner_b})

    def call(method, session_id, via=transport, **params):
        return server.dispatch({"id": 1, "method": method, "params": {"session_id": session_id, **params}}, transport=via)

    try:
        # Same profile, rebuilt parent + reminted UI sid -> full control
        assert [r["subagent_id"] for r in call("subagent.list", "ui-new-a")["result"]["subagents"]] == ["sa-tui-1"]
        assert call("subagent.tail", "ui-new-a", subagent_id="sa-tui-1")["result"]["available"] is True
        assert call("subagent.steer", "ui-new-a", subagent_id="sa-tui-1", text="adjust")["result"]["status"] == "queued"
        assert call("subagent.interrupt", "ui-new-a", subagent_id="sa-tui-1")["result"]["found"] is True

        # Cross-profile store (same session_id "conv-tui", different home) -> DENIED across all 4 verbs
        assert call("subagent.list", "ui-new-b")["result"]["subagents"] == []
        assert call("subagent.tail", "ui-new-b", subagent_id="sa-tui-1")["result"]["available"] is False
        st_b = call("subagent.steer", "ui-new-b", subagent_id="sa-tui-1", text="nope")["result"]
        assert st_b["status"] == "rejected" and st_b["reason"] == "not_owned_or_inactive"
        int_b = call("subagent.interrupt", "ui-new-b", subagent_id="sa-tui-1")["result"]
        assert int_b["found"] is False and int_b["reason"] == "not_owned_or_inactive"

        # Foreign transport -> DENIED
        assert "error" in call("subagent.interrupt", "ui-new-a", via=foreign_transport, subagent_id="sa-tui-1")
        assert steered == ["adjust"] and len(stopped) == 1
    finally:
        _unregister_subagent("sa-tui-1")
        store_a.close()
        store_b.close()


def test_gateway_tools_subagent_control_reports_detached_honestly():
    """GatewayProcessView.subagent_control must not claim a child 'likely finished' when the gateway
    reports reason='not_owned_or_inactive'."""
    from hermes_cli.gateway_tools import GatewayProcessView

    responses = {
        "detached": {"found": False, "subagent_id": "sa-1", "reason": "not_owned_or_inactive"},
        "finished": {"found": False, "subagent_id": "sa-2", "reason": "already_finished"},
    }
    conn = SimpleNamespace(call=lambda method, **kw: responses["detached" if kw["subagent_id"] == "sa-1" else "finished"])
    view = GatewayProcessView(SimpleNamespace(connection=conn, session_id="sess-1"))

    err_detached = view.subagent_control("stop", "sa-1")["error"]
    assert "likely finished" not in err_detached
    assert "not controllable" in err_detached

    err_finished = view.subagent_control("stop", "sa-2")["error"]
    assert "likely finished" in err_finished
