"""Real multiprocess coordination tests: races, crashes, stale ownership.

Every child is a separate OS process with its own SQLite connection against the
same isolated HERMES_HOME — no mocked single-process shortcuts.
"""
import json
import os
import selectors
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import coordination as co

REPO_ROOT = Path(__file__).resolve().parents[2]

_CLAIM_DRIVER = """
import json, sys
from hermes_cli import coordination as co
res = co.claim(sys.argv[1], "path", sys.argv[2])
print(json.dumps(res))
"""

_CLAIM_HOLD_DRIVER = """
import json, sys, time
from hermes_cli import coordination as co
res = co.claim(sys.argv[1], "path", sys.argv[2])
print(json.dumps(res), flush=True)
time.sleep(120)
"""

_RACE_DRIVER = """
import json, sys, time
from hermes_cli import coordination as co
res = co.claim(sys.argv[1], "path", sys.argv[2])
print(json.dumps(res), flush=True)
time.sleep(60)
"""


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    yield tmp_path


def _spawn(code, home, *args):
    env = dict(os.environ)
    env["HERMES_HOME"] = str(home)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.Popen([sys.executable, "-c", code, *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env, cwd=str(REPO_ROOT))


def _json_out(proc, timeout=60):
    out, err = proc.communicate(timeout=timeout)
    assert proc.returncode == 0, f"child failed: {err[-2000:]}"
    return json.loads(out.strip().splitlines()[-1])


def _readline_json(proc, timeout=30):
    """Read one JSON line with a timeout so a child that dies before printing
    fails the test instead of hanging it."""
    assert proc.stdout is not None
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    try:
        if not sel.select(timeout):
            raise AssertionError(f"child did not print a result within {timeout}s")
        line = proc.stdout.readline()
        if not line:
            raise AssertionError("child exited before printing a result")
        return json.loads(line)
    finally:
        sel.close()


class TestClaimRaces:
    def test_eight_processes_one_winner(self, _home):
        procs = [_spawn(_RACE_DRIVER, _home, "path:/race", f"sess-{i}") for i in range(8)]
        try:
            results = [_readline_json(p) for p in procs]
            winners = [r for r in results if r.get("ok")]
            losers = [r for r in results if not r.get("ok")]
            assert len(winners) == 1, results
            assert len(losers) == 7
            held = co.get_claim("path:/race")
            assert held is not None
            owner = held["owner_session"]
            assert all(r["conflict"]["owner_session"] == owner for r in losers)
            assert all(r["conflict"]["reason"] == "owner-live" for r in losers)
        finally:
            for p in procs:
                p.kill()
            for p in procs:
                p.wait(timeout=10)

    def test_crashed_owner_reclaimed(self, _home):
        child = _spawn(_CLAIM_DRIVER, _home, "path:/crash", "sess-dead")
        assert _json_out(child)["ok"]
        res = co.claim("path:/crash", "path", "sess-new")
        assert res["ok"]
        assert res["reclaimed_from"]["reason"] == "owner-dead"

    def test_killed_owner_reclaimed(self, _home):
        child = _spawn(_CLAIM_HOLD_DRIVER, _home, "path:/kill", "sess-killed")
        first = _readline_json(child)
        assert first["ok"]
        os.kill(child.pid, signal.SIGKILL)
        child.wait(timeout=10)
        res = co.claim("path:/kill", "path", "sess-new")
        assert res["ok"]
        assert res["reclaimed_from"]["reason"] == "owner-dead"

    def test_live_owner_not_reclaimed(self, _home):
        child = _spawn(_CLAIM_HOLD_DRIVER, _home, "path:/live", "sess-live")
        try:
            assert _readline_json(child)["ok"]
            res = co.claim("path:/live", "path", "sess-other")
            assert not res["ok"] and res["conflict"]["reason"] == "owner-live"
        finally:
            child.kill()
            child.wait(timeout=10)
