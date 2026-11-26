"""Regression tests for the interactive CLI exit usage/cost receipt."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

from cli import HermesCLI
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence_assembly import open_persistence, profile_scope


def _make_cli(session_id: str, session_db=None) -> HermesCLI:
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj.session_id = session_id
    cli_obj.conversation_history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    cli_obj.agent = None
    cli_obj._session_db = session_db
    cli_obj.session_start = datetime.now()
    return cli_obj


def _seed_session(store, session_id: str, *, source: str = "cli", parent_session_id: str | None = None,
                  lineage_kind: SessionLineageKind = SessionLineageKind.NONE, model: str = "gpt-5") -> None:
    store.sessions.create(NewSession(
        session_id=session_id,
        source=source,
        model=model,
        parent_session_id=parent_session_id,
        lineage_kind=lineage_kind,
    ))


def _record_direct(store, session_id: str, *, inp: int, out: int, cost: float | None,
                   cost_status: str | None = "estimated", model: str = "gpt-5",
                   cache_read: int = 0, cache_write: int = 0, reasoning: int = 0,
                   actual_cost: float | None = None) -> None:
    store.usage.queue_usage(
        session_id,
        UsageDelta(
            tokens=TokenCounts(
                input_tokens=inp,
                output_tokens=out,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                reasoning_tokens=reasoning,
            ),
            api_call_count=1,
            estimated_cost_usd=cost,
            actual_cost_usd=actual_cost,
            cost_status=cost_status,
            cost_source="table" if cost is not None else "none",
            route=BillingRoute(model=model, billing_provider="openai", billing_base_url="https://api.openai.com/v1"),
        ),
    )


class TestExitSummaryUsageReceipt:
    def test_direct_only_known_cost_no_double_counting(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        sid = "20261126_000001_direct"
        with open_persistence(profile_scope()) as store:
            _seed_session(store, sid)
            _record_direct(store, sid, inp=1000, out=500, cost=0.0420)
            store.usage.flush_usage()

            cli_obj = _make_cli(sid, session_db=store)
            with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
                cli_obj._print_exit_summary(clear_screen=False)

        out = capsys.readouterr().out
        assert "Usage:          1,500 tokens (1,000 in, 500 out) · $0.0420" in out
        # Direct-only: no breakdown line
        assert "direct " not in out
        assert "aux " not in out
        assert "delegated " not in out

    def test_direct_plus_auxiliary_no_double_counting(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        sid = "20261126_000002_aux"
        with open_persistence(profile_scope()) as store:
            _seed_session(store, sid)
            _record_direct(store, sid, inp=1000, out=500, cost=0.0420)
            store.usage.record_auxiliary_usage(
                sid,
                "compression",
                model="gpt-4o-mini",
                billing_provider="openai",
                tokens=TokenCounts(input_tokens=400, output_tokens=100),
                estimated_cost_usd=0.0130,
            )
            store.usage.flush_usage()

            cli_obj = _make_cli(sid, session_db=store)
            with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
                cli_obj._print_exit_summary(clear_screen=False)

        out = capsys.readouterr().out
        assert "Usage:          2,000 tokens (1,400 in, 600 out) · $0.0550" in out
        assert "direct 1,500 ($0.0420) · aux 500 ($0.0130)" in out
        assert "delegated " not in out

    def test_direct_plus_delegated_nested_and_multi_child(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        parent_id = "20261126_000003_parent"
        child1_id = "20261126_000003_child1"
        child2_id = "20261126_000003_child2"
        grandchild_id = "20261126_000003_grandchild"
        branch_id = "20261126_000003_branch"

        with open_persistence(profile_scope()) as store:
            _seed_session(store, parent_id)
            _record_direct(store, parent_id, inp=1000, out=500, cost=0.0400)

            # Delegated child 1 (explicit _delegate_from marker)
            _seed_session(store, child1_id, source="subagent", parent_session_id=parent_id,
                          lineage_kind=SessionLineageKind.DELEGATE)
            _record_direct(store, child1_id, inp=2000, out=500, cost=0.0500)

            # Delegated child 2 (parent_session_id only, plus its own aux)
            _seed_session(store, child2_id, source="subagent", parent_session_id=parent_id)
            _record_direct(store, child2_id, inp=1000, out=200, cost=0.0200)
            store.usage.record_auxiliary_usage(
                child2_id, "vision", model="gemini-2.5-flash",
                tokens=TokenCounts(input_tokens=300, output_tokens=100),
                estimated_cost_usd=0.0050,
            )

            # Nested grandchild under child1
            _seed_session(store, grandchild_id, source="subagent", parent_session_id=child1_id,
                          lineage_kind=SessionLineageKind.DELEGATE)
            _record_direct(store, grandchild_id, inp=800, out=200, cost=0.0150)

            # A /branch child must NOT be counted as delegated
            _seed_session(store, branch_id, source="cli", parent_session_id=parent_id,
                          lineage_kind=SessionLineageKind.BRANCH)
            _record_direct(store, branch_id, inp=9999, out=9999, cost=9.9999)

            store.usage.flush_usage()

            cli_obj = _make_cli(parent_id, session_db=store)
            with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
                cli_obj._print_exit_summary(clear_screen=False)

        out = capsys.readouterr().out
        # Direct: 1,500 ($0.0400)
        # Delegated: child1 (2,500, $0.05) + child2 (1,200 + 400 = 1,600, $0.025) + grandchild (1,000, $0.015) = 5,100 ($0.0900)
        # Total: 6,600 tokens (5,100 in, 1,500 out), $0.1300
        assert "Usage:          6,600 tokens (5,100 in, 1,500 out) · $0.1300" in out
        assert "direct 1,500 ($0.0400) · delegated 5,100 ($0.0900)" in out
        assert "9.9999" not in out

    def test_unknown_cost_vs_genuine_zero_cost(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        sid_unknown = "20261126_000004_unknown"
        sid_zero = "20261126_000004_zero"

        with open_persistence(profile_scope()) as store:
            _seed_session(store, sid_unknown)
            _record_direct(store, sid_unknown, inp=1000, out=500, cost=None, cost_status="unknown", model="local/llama")
            _seed_session(store, sid_zero)
            _record_direct(store, sid_zero, inp=1000, out=500, cost=0.0, cost_status="estimated", model="free-tier")
            store.usage.flush_usage()

            with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
                _make_cli(sid_unknown, session_db=store)._print_exit_summary(clear_screen=False)
                out_unknown = capsys.readouterr().out
                _make_cli(sid_zero, session_db=store)._print_exit_summary(clear_screen=False)
                out_zero = capsys.readouterr().out

        assert "Usage:          1,500 tokens (1,000 in, 500 out) · cost unknown" in out_unknown
        assert "$0.0000" not in out_unknown
        assert "Usage:          1,500 tokens (1,000 in, 500 out) · $0.0000" in out_zero

    def test_partial_known_plus_unknown_cost(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        sid = "20261126_000005_partial"
        with open_persistence(profile_scope()) as store:
            _seed_session(store, sid)
            _record_direct(store, sid, inp=1000, out=500, cost=0.0420, cost_status="estimated")
            # Unpriced auxiliary call (estimated_cost_usd=None)
            store.usage.record_auxiliary_usage(
                sid,
                "title_generation",
                model="local/tiny",
                tokens=TokenCounts(input_tokens=200, output_tokens=50),
                estimated_cost_usd=None,
            )
            store.usage.flush_usage()

            cli_obj = _make_cli(sid, session_db=store)
            with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
                cli_obj._print_exit_summary(clear_screen=False)

        out = capsys.readouterr().out
        assert "Usage:          1,750 tokens (1,200 in, 550 out) · $0.0420 + unpriced" in out
        assert "direct 1,500 ($0.0420) · aux 250 (cost unknown)" in out

    def test_no_usage_closed_db_and_errors_do_not_raise(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        sid_empty = "20261126_000006_empty"
        with open_persistence(profile_scope()) as store:
            _seed_session(store, sid_empty)
            with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
                _make_cli(sid_empty, session_db=store)._print_exit_summary(clear_screen=False)
                out_empty = capsys.readouterr().out
        assert "Usage:" not in out_empty
        assert "Messages:" in out_empty

        # Closed persistence handle must not raise
        with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
            _make_cli(sid_empty, session_db=store)._print_exit_summary(clear_screen=False)
            out_closed = capsys.readouterr().out
        assert "Usage:" not in out_closed
        assert "Messages:" in out_closed

        # Broken DB / MagicMock must not raise or print garbage
        broken_db = MagicMock()
        broken_db.get_session_title.return_value = None
        broken_db.get_compression_tip.return_value = None
        broken_db.get_session_usage_receipt.side_effect = RuntimeError("db exploded")
        with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
            _make_cli(sid_empty, session_db=broken_db)._print_exit_summary(clear_screen=False)
            out_broken = capsys.readouterr().out
        assert "Usage:" not in out_broken
        assert "Messages:" in out_broken

    def test_queued_token_deltas_flushed_for_read_without_explicit_flush(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        sid = "20261126_000007_queued"
        with open_persistence(profile_scope()) as store:
            _seed_session(store, sid)
            _record_direct(store, sid, inp=1000, out=500, cost=0.0420)
            # Intentionally do NOT call store.usage.flush_usage() here:
            # session_usage_receipt() must call holder.flush_for_read() before reading.
            holder = store.usage._store.holder()
            cli_obj = _make_cli(sid, session_db=store)
            with (
                patch("hermes_cli.profiles.get_active_profile_name", return_value="default"),
                patch.object(holder, "flush_for_read", wraps=holder.flush_for_read) as spy_flush,
            ):
                cli_obj._print_exit_summary(clear_screen=False)

        assert spy_flush.call_count >= 1
        out = capsys.readouterr().out
        assert "Usage:          1,500 tokens (1,000 in, 500 out) · $0.0420" in out

    def test_reset_child_excludes_parent_and_parent_delegates(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        parent_id = "20261126_000008_parent"
        parent_delegate_id = "20261126_000008_parent_delegate"
        reset_id = "20261126_000008_reset"

        with open_persistence(profile_scope()) as store:
            _seed_session(store, parent_id)
            _record_direct(store, parent_id, inp=2000, out=500, cost=0.0600)

            _seed_session(
                store,
                parent_delegate_id,
                source="subagent",
                parent_session_id=parent_id,
                lineage_kind=SessionLineageKind.DELEGATE,
            )
            _record_direct(store, parent_delegate_id, inp=3000, out=1000, cost=0.0800)

            _seed_session(
                store,
                reset_id,
                source="cli",
                parent_session_id=parent_id,
                lineage_kind=SessionLineageKind.RESET,
            )
            _record_direct(store, reset_id, inp=500, out=100, cost=0.0150)

            cli_obj = _make_cli(reset_id, session_db=store)
            with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
                cli_obj._print_exit_summary(clear_screen=False)

        out = capsys.readouterr().out
        assert "Usage:          600 tokens (500 in, 100 out) · $0.0150" in out
        assert "delegated " not in out
        assert "0.0600" not in out
        assert "0.0800" not in out

    def test_resumed_delegate_child_excludes_parent_usage(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        parent_id = "20261126_000009_parent"
        delegate_id = "20261126_000009_delegate"

        with open_persistence(profile_scope()) as store:
            _seed_session(store, parent_id)
            _record_direct(store, parent_id, inp=2000, out=500, cost=0.0600)

            _seed_session(
                store,
                delegate_id,
                source="subagent",
                parent_session_id=parent_id,
                lineage_kind=SessionLineageKind.DELEGATE,
            )
            _record_direct(store, delegate_id, inp=400, out=100, cost=0.0120)

            cli_obj = _make_cli(delegate_id, session_db=store)
            with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
                cli_obj._print_exit_summary(clear_screen=False)

        out = capsys.readouterr().out
        assert "Usage:          500 tokens (400 in, 100 out) · $0.0120" in out
        assert "0.0600" not in out

    def test_reasoning_tokens_not_double_counted_in_total(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        sid = "20261126_000010_reasoning"
        with open_persistence(profile_scope()) as store:
            _seed_session(store, sid)
            _record_direct(store, sid, inp=1000, out=500, reasoning=200, cost=0.0420)
            store.usage.flush_usage()

            cli_obj = _make_cli(sid, session_db=store)
            with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
                cli_obj._print_exit_summary(clear_screen=False)

        out = capsys.readouterr().out
        assert "Usage:          1,500 tokens (1,000 in, 500 out, incl. 200 reasoning) · $0.0420" in out
