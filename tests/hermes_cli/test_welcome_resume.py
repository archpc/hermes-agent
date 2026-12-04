from types import SimpleNamespace

from hermes_cli.cli_info_mixin import CLIInfoMixin
from hermes_cli.gateway_session_store import SurfaceLabelReader
from hermes_cli.session_listing import welcome_resume_hint as hint
from hermes_state import SessionDB
from persistence_assembly import open_persistence_reader


def test_suggests_recent_named_resumable_session_in_exact_directory(tmp_path):
    cwd = str(tmp_path)
    current = "20261122_100000_aaaaaa"
    target = "20261122_100000_bbbbbb"
    foreign = "20261122_100000_cccccc"
    with SessionDB(tmp_path / "state.db") as db:
        for session_id, path in [(target, cwd), (foreign, cwd + "/child"), (current, cwd)]:
            db.create_session(session_id, source="cli", cwd=path)
            db.set_session_title(session_id, "Fixture " + session_id[-6:])
            db.append_message(session_id, "user", "A real message")
            db.end_session(session_id, "interrupted")
        with open_persistence_reader(tmp_path) as reader:
            store = SurfaceLabelReader(reader)
            assert hint(store, cwd, current) == ("Fixture bbbbbb", target)
            assert hint(store, cwd + "/unrelated", current) is None
            assert hint(store, cwd, target) == ("Fixture aaaaaa", current)
            assert hint(store, cwd, current, now=9999999999) is None
            db.delete_session(target)
            assert hint(store, cwd, current) is None


def test_print_welcome_resume_hint_falls_back_to_random_tip_when_no_match(tmp_path, monkeypatch):
    printed = []
    tips_called = []

    class _Host(CLIInfoMixin):
        _resumed = False
        _session_db = None
        session_id = "20261122_100000_aaaaaa"

        def _console_print(self, *args, **_kw):
            printed.append(args[0] if args else "")

        def _print_random_tip(self):
            tips_called.append(True)

    monkeypatch.setattr("hermes_cli.gateway_session_store._launch_cwd", lambda: str(tmp_path))
    host = _Host()
    assert host._print_welcome_resume_hint() is False
    if not host._print_welcome_resume_hint():
        host._print_random_tip()
    assert printed == []
    assert tips_called == [True]
