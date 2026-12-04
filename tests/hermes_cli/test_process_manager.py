"""Offline tests for hermes_cli.process_identity extensions, process_manager, and ps CLI."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from hermes_cli import process_identity as pi
from hermes_cli import process_manager as pm


def _spawn_sleeper() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _setup_home(monkeypatch, tmp_path: Path) -> Path:
    home = tmp_path / "hermes_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def test_ledger_entry_backward_compatible_and_register_child_detail(monkeypatch, tmp_path):
    home = _setup_home(monkeypatch, tmp_path)
    # Legacy entry without new fields must still load cleanly
    legacy = [{
        "pid": os.getpid(),
        "create_time": pi._process_create_time(),
        "purpose": "cli",
        "install": pi.install_id(),
        "spawner_pid": None,
        "spawner_create": None,
        "registered_at": time.time(),
        "argv": "hermes",
    }]
    (home / pi.LEDGER_FILENAME).write_text(json.dumps(legacy), encoding="utf-8")

    proc = _spawn_sleeper()
    try:
        script = tmp_path / "mcp_srv.py"
        script.write_text("# dummy", encoding="utf-8")
        ok = pi.register_child(
            proc.pid,
            "mcp-helper",
            detail={
                "subsystem": "mcp",
                "lifecycle_policy": "session-scoped",
                "ownership_mode": "exclusive",
                "worker_id": "rea",
                "resolved_release": str(script),
                "health": "healthy",
                "restart_budget_remaining": 3,
            },
        )
        assert ok is True
        snap = pm.list_processes(hermes_home=home)
        by_id = {p["id"]: p for p in snap["processes"]}
        assert f"mcp:rea:{proc.pid}" in by_id
        rec = by_id[f"mcp:rea:{proc.pid}"]
        assert rec["subsystem"] == "mcp"
        assert rec["lifecycle_policy"] == "session-scoped"
        assert rec["ownership_mode"] == "exclusive"
        assert rec["resolved_release"] == os.path.realpath(str(script))
        assert rec["alive"] is True
        assert rec["orphan"] is False
        assert rec["restart_budget_remaining"] == 3
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_pid_reuse_protection_never_signals_stranger(monkeypatch, tmp_path):
    home = _setup_home(monkeypatch, tmp_path)
    stranger = _spawn_sleeper()
    try:
        # Ledger claims stranger.pid was born 5000 seconds earlier (different incarnation)
        entries = [{
            "pid": stranger.pid,
            "create_time": 1000.0,
            "purpose": "mcp-helper",
            "install": pi.install_id(),
            "spawner_pid": 999999,
            "spawner_create": 999.0,
            "registered_at": 1000.0,
            "argv": "old-helper",
            "subsystem": "mcp",
            "worker_id": "old",
        }]
        (home / pi.LEDGER_FILENAME).write_text(json.dumps(entries), encoding="utf-8")

        snap = pm.list_processes(hermes_home=home)
        assert snap["summary"]["stale"] == 1
        rec = snap["processes"][0]
        assert rec["alive"] is False
        assert rec["stale"] is True
        assert rec["stale_reason"] == "pid_reused"

        # stop_process and reap_processes(apply=True) must NOT kill the stranger
        reap_res = pm.reap_processes(apply=True, hermes_home=home)
        assert stranger.poll() is None
        assert rec["id"] in reap_res["reconciled"]
        assert rec["id"] not in reap_res["reaped"]
    finally:
        stranger.terminate()
        stranger.wait(timeout=5)


def test_orphan_detection_and_reap_dry_run_vs_apply(monkeypatch, tmp_path):
    home = _setup_home(monkeypatch, tmp_path)
    orphan_proc = _spawn_sleeper()
    try:
        birth = pi.process_birth(psutil.Process(orphan_proc.pid))
        entries = [{
            "pid": orphan_proc.pid,
            "create_time": birth,
            "purpose": "mcp-helper",
            "install": pi.install_id(),
            "spawner_pid": 999998,  # dead spawner
            "spawner_create": 100.0,
            "registered_at": birth,
            "argv": "orphan-helper",
            "subsystem": "mcp",
            "worker_id": "orphan_srv",
            "lifecycle_policy": "session-scoped",
        }]
        (home / pi.LEDGER_FILENAME).write_text(json.dumps(entries), encoding="utf-8")

        snap = pm.list_processes(hermes_home=home, orphans_only=True)
        assert snap["summary"]["orphans"] == 1
        assert snap["processes"][0]["orphan"] is True
        assert snap["processes"][0]["health"] == "orphaned"

        dry = pm.reap_processes(apply=False, hermes_home=home)
        assert dry["applied"] is False
        assert len(dry["would_reap"]) == 1
        assert orphan_proc.poll() is None

        applied = pm.reap_processes(apply=True, hermes_home=home)
        assert applied["applied"] is True
        assert f"mcp:orphan_srv:{orphan_proc.pid}" in applied["reaped"]
        orphan_proc.wait(timeout=5)
        assert orphan_proc.poll() is not None
    finally:
        if orphan_proc.poll() is None:
            orphan_proc.kill()
            orphan_proc.wait(timeout=5)


def test_multi_source_aggregation_stale_reconciliation_and_release_drift(monkeypatch, tmp_path):
    home = _setup_home(monkeypatch, tmp_path)
    live_gw = _spawn_sleeper()
    try:
        gw_birth = pi.process_birth(psutil.Process(live_gw.pid))
        # 1. gateway_state.json with release drift
        old_rel = tmp_path / "old_release"
        old_rel.mkdir()
        cur_rel = tmp_path / "current_release"
        cur_rel.mkdir()
        (home / "gateway_state.json").write_text(json.dumps({
            "pid": live_gw.pid,
            "create_time": gw_birth,
            "gateway_state": "running",
            "resolved_release": str(old_rel),
            "argv": "hermes gateway run",
        }), encoding="utf-8")

        # 2. processes.json with a stale running entry
        (home / "processes.json").write_text(json.dumps({
            "proc_dead1": {
                "id": "proc_dead1",
                "command": "sleep 99",
                "pid": 999997,
                "started_at": 100.0,
                "exited": False,
            }
        }), encoding="utf-8")

        # 3. coordination.db async_delegations with a stale owner
        db_path = home / "coordination.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE async_delegations ("
            "delegation_id TEXT PRIMARY KEY, origin_session TEXT, parent_session_id TEXT, "
            "state TEXT, dispatched_at REAL, owner_pid INTEGER, owner_started_at INTEGER, delivery_state TEXT)"
        )
        conn.execute(
            "INSERT INTO async_delegations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("abc123", "sess1", "sess1", "running", time.time(), 999996, 100, "pending"),
        )
        conn.commit()
        conn.close()

        # 4. tmux watch.pid (stale)
        watch_dir = home / "cache" / "hermes-tmux" / "sessions" / "dev"
        watch_dir.mkdir(parents=True)
        (watch_dir / "watch.pid").write_text(json.dumps({"pid": 999995, "create_time": 100.0}), encoding="utf-8")

        snap = pm.list_processes(hermes_home=home, installed_release=str(cur_rel))
        ids = {p["id"]: p for p in snap["processes"]}
        assert f"gw:{live_gw.pid}" in ids
        assert ids[f"gw:{live_gw.pid}"]["release_drift"] is True
        assert ids[f"gw:{live_gw.pid}"]["alive"] is True
        assert "proc_dead1" in ids and ids["proc_dead1"]["stale"] is True
        assert "deleg_abc123" in ids and ids["deleg_abc123"]["stale"] is True
        assert "tmux:dev:999995" in ids and ids["tmux:dev:999995"]["stale"] is True
        assert snap["summary"]["release_drift"] >= 1
        assert snap["summary"]["stale"] >= 3

        reap = pm.reap_processes(apply=True, hermes_home=home)
        assert "proc_dead1" in reap["reconciled"]
        procs_after = json.loads((home / "processes.json").read_text(encoding="utf-8"))
        assert procs_after["proc_dead1"]["exited"] is True
    finally:
        live_gw.terminate()
        live_gw.wait(timeout=5)


def test_detached_descendants_and_outcome_uncertain_lifecycle(monkeypatch, tmp_path):
    home = _setup_home(monkeypatch, tmp_path)
    parent = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, sys, time; "
         "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
         "time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Wait briefly for child to spawn
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if psutil.Process(parent.pid).children():
                break
            time.sleep(0.05)

        pi.register_child(
            parent.pid,
            "mcp-helper",
            detail={
                "subsystem": "mcp",
                "worker_id": "tree_srv",
                "ownership_mode": "shared",
                "outcome_uncertain": True,
                "restart_budget_remaining": 1,
            },
        )
        rec = pm.inspect_process(f"mcp:tree_srv:{parent.pid}", hermes_home=home)
        assert rec is not None
        assert len(rec["descendants"]) >= 1
        assert rec["outcome_uncertain"] is True

        # Restart without force must refuse when outcome_uncertain is True
        rst_blocked = pm.restart_process(rec["id"], force=False, hermes_home=home)
        assert rst_blocked["ok"] is False
        assert rst_blocked["error"] == "outcome_uncertain_requires_force"

        # Stop preserves outcome_uncertain and drains shared service
        stop_res = pm.stop_process(rec["id"], timeout=2.0, hermes_home=home)
        assert stop_res["ok"] is True
        assert stop_res["drained"] is True
        assert stop_res["outcome_uncertain"] is True
    finally:
        for child in psutil.Process(parent.pid).children(recursive=True) if psutil.pid_exists(parent.pid) else []:
            child.kill()
        if parent.poll() is None:
            parent.kill()
        parent.wait(timeout=5)


def test_cli_subcommands_ps_inspect_stop_restart_reap(monkeypatch, tmp_path, capsys):
    _setup_home(monkeypatch, tmp_path)
    proc = _spawn_sleeper()
    try:
        pi.register_child(
            proc.pid,
            "mcp-helper",
            detail={"subsystem": "mcp", "worker_id": "cli_test", "restart_budget_remaining": 2},
        )
        import argparse
        from hermes_cli.subcommands.ps import build_ps_parsers

        parser = argparse.ArgumentParser(prog="hermes")
        subparsers = parser.add_subparsers(dest="command")
        build_ps_parsers(subparsers)

        # Verify main.py wires build_ps_parsers and registers all 5 subcommands
        main_src = (Path(__file__).resolve().parents[2] / "hermes_cli" / "main.py").read_text(encoding="utf-8")
        assert "build_ps_parsers" in main_src
        for cmd_name in ("ps", "inspect", "stop", "restart", "reap"):
            assert f'"{cmd_name}"' in main_src

        args = parser.parse_args(["ps", "--tree", "--json"])
        assert args.func(args) == 0
        ps_out = json.loads(capsys.readouterr().out)
        assert any(p["id"] == f"mcp:cli_test:{proc.pid}" for p in ps_out["processes"])

        args = parser.parse_args(["inspect", f"mcp:cli_test:{proc.pid}", "--json"])
        assert args.func(args) == 0
        insp_out = json.loads(capsys.readouterr().out)
        assert insp_out["pid"] == proc.pid

        args = parser.parse_args(["reap", "--json"])
        assert args.func(args) == 0
        reap_out = json.loads(capsys.readouterr().out)
        assert reap_out["applied"] is False

        args = parser.parse_args(["restart", f"mcp:cli_test:{proc.pid}", "--no-wait", "--json"])
        assert args.func(args) == 0
        rst_out = json.loads(capsys.readouterr().out)
        assert rst_out["ok"] is True
        assert rst_out["ready"] is None
        assert rst_out["restart_budget_remaining"] == 1
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


def test_ps_fallback_when_psutil_unavailable(monkeypatch):
    # Ensure _probe_via_ps works on current process when psutil is bypassed
    res = pm._probe_via_ps(os.getpid())
    if os.name != "nt":
        assert res is not None
        assert res["pid"] == os.getpid()
        assert res["rss_bytes"] is not None


def test_health_counts_distinguish_exited_stale_and_unhealthy(monkeypatch, tmp_path):
    home = _setup_home(monkeypatch, tmp_path)
    unhealthy_gw = _spawn_sleeper()
    try:
        gw_birth = pi.process_birth(psutil.Process(unhealthy_gw.pid))
        (home / "gateway_state.json").write_text(json.dumps({
            "pid": unhealthy_gw.pid,
            "create_time": gw_birth,
            "gateway_state": "startup_failed",
            "error_message": "port in use",
        }), encoding="utf-8")
        (home / "processes.json").write_text(json.dumps({
            "proc_done": {
                "id": "proc_done",
                "command": "echo hi",
                "pid": 999991,
                "started_at": 100.0,
                "exited": True,
            },
        }), encoding="utf-8")
        (home / pi.LEDGER_FILENAME).write_text(json.dumps([{
            "pid": 999992,
            "create_time": 100.0,
            "purpose": "mcp-helper",
            "install": pi.install_id(),
            "spawner_pid": 999990,
            "spawner_create": 99.0,
            "registered_at": 100.0,
            "argv": "dead-mcp",
            "subsystem": "mcp",
            "worker_id": "dead_srv",
        }]), encoding="utf-8")

        snap = pm.list_processes(hermes_home=home)
        summary = snap["summary"]
        assert summary["total"] == 3
        assert summary["alive"] == 1
        assert summary["exited"] == 1
        assert summary["stale"] == 1
        assert summary["unhealthy"] == 1
    finally:
        unhealthy_gw.terminate()
        unhealthy_gw.wait(timeout=5)


def test_legacy_process_with_host_start_time_is_stoppable(monkeypatch, tmp_path):
    from gateway.status import get_process_start_time

    home = _setup_home(monkeypatch, tmp_path)
    legacy_proc = _spawn_sleeper()
    try:
        host_start = get_process_start_time(legacy_proc.pid)
        if host_start is None:
            pytest.skip("get_process_start_time unavailable on this platform")
        (home / "processes.json").write_text(json.dumps({
            "proc_legacy": {
                "id": "proc_legacy",
                "command": "sleep 60",
                "pid": legacy_proc.pid,
                "host_start_time": host_start,
                "exited": False,
            },
        }), encoding="utf-8")
        rec = pm.inspect_process("proc_legacy", hermes_home=home)
        assert rec is not None
        assert rec["alive"] is True
        res = pm.stop_process("proc_legacy", timeout=2.0, hermes_home=home)
        assert res["ok"] is True
        legacy_proc.wait(timeout=5)
    finally:
        if legacy_proc.poll() is None:
            legacy_proc.kill()
            legacy_proc.wait(timeout=5)


def test_restart_process_bounded_readiness_wait_and_failure_reporting(monkeypatch, tmp_path):
    home = _setup_home(monkeypatch, tmp_path)
    old_mcp = _spawn_sleeper()
    new_mcp = None
    try:
        pi.register_child(
            old_mcp.pid,
            "mcp-helper",
            detail={"subsystem": "mcp", "worker_id": "rea", "restart_budget_remaining": 4},
        )
        # 1. Timeout when no replacement spawns
        res_timeout = pm.restart_process(
            f"mcp:rea:{old_mcp.pid}", timeout=2.0, wait=True, wait_timeout=0.3, hermes_home=home,
        )
        assert res_timeout["ok"] is False
        assert res_timeout["ready"] is False
        assert res_timeout["error"] == "replacement_not_started"
        assert res_timeout.get("actionable_hint")

        # 2. Success when replacement registers healthy
        old_mcp2 = _spawn_sleeper()
        pi.register_child(
            old_mcp2.pid,
            "mcp-helper",
            detail={"subsystem": "mcp", "worker_id": "rea", "restart_budget_remaining": 4},
        )
        new_mcp = _spawn_sleeper()
        orig_stop = pm.stop_process

        def _stop_and_respawn(proc_id, **kwargs):
            r = orig_stop(proc_id, **kwargs)
            if r.get("ok"):
                pi.register_child(
                    new_mcp.pid,
                    "mcp-helper",
                    detail={"subsystem": "mcp", "worker_id": "rea", "health": "healthy"},
                )
            return r

        monkeypatch.setattr(pm, "stop_process", _stop_and_respawn)
        res_ok = pm.restart_process(
            f"mcp:rea:{old_mcp2.pid}", timeout=2.0, wait=True, wait_timeout=2.0, hermes_home=home,
        )
        assert res_ok["ok"] is True
        assert res_ok["ready"] is True
        assert res_ok["old_pid"] == old_mcp2.pid
        assert res_ok["new_pid"] == new_mcp.pid
        assert res_ok["replacement_id"] == f"mcp:rea:{new_mcp.pid}"
    finally:
        for p in (old_mcp, new_mcp):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=5)


def test_restart_readiness_distinguishes_draining_deferred_startup_failed_and_starting(monkeypatch, tmp_path):
    home = _setup_home(monkeypatch, tmp_path)
    old_gw = _spawn_sleeper()
    new_gw = _spawn_sleeper()
    try:
        old_birth = pi.process_birth(psutil.Process(old_gw.pid))
        new_birth = pi.process_birth(psutil.Process(new_gw.pid))
        old_rec = {
            "id": f"gw:{old_gw.pid}",
            "pid": old_gw.pid,
            "create_time": old_birth,
            "boot_start": None,
            "boot_id": None,
            "subsystem": "gateway",
            "worker": "",
        }
        # 1. Draining
        (home / "gateway_state.json").write_text(json.dumps({
            "pid": old_gw.pid, "create_time": old_birth, "gateway_state": "draining",
        }), encoding="utf-8")
        res_drain = pm._wait_for_restart_readiness(
            home=home, old_rec=old_rec, exit_timeout=0.15, wait_timeout=0.15, poll_interval=0.05,
        )
        assert res_drain["ok"] is False and res_drain["error"] == "draining"

        # 2. Deferred restart (restart_requested=True while running)
        (home / "gateway_state.json").write_text(json.dumps({
            "pid": old_gw.pid, "create_time": old_birth,
            "gateway_state": "running", "restart_requested": True,
        }), encoding="utf-8")
        res_def = pm._wait_for_restart_readiness(
            home=home, old_rec=old_rec, exit_timeout=0.15, wait_timeout=0.15, poll_interval=0.05,
        )
        assert res_def["ok"] is False and res_def["error"] == "restart_deferred"

        # Now terminate old_gw and test replacement states
        old_gw.terminate()
        old_gw.wait(timeout=5)

        # 3. Replacement still "starting" -> startup_not_ready
        (home / "gateway_state.json").write_text(json.dumps({
            "pid": new_gw.pid, "create_time": new_birth, "gateway_state": "starting",
        }), encoding="utf-8")
        res_starting = pm._wait_for_restart_readiness(
            home=home, old_rec=old_rec, exit_timeout=0.5, wait_timeout=0.15, poll_interval=0.05,
        )
        assert res_starting["ok"] is False and res_starting["error"] == "startup_not_ready"

        # 4. Replacement "startup_failed" -> startup_failed
        (home / "gateway_state.json").write_text(json.dumps({
            "pid": new_gw.pid, "create_time": new_birth,
            "gateway_state": "startup_failed", "error_message": "bind failed",
        }), encoding="utf-8")
        res_failed = pm._wait_for_restart_readiness(
            home=home, old_rec=old_rec, exit_timeout=0.5, wait_timeout=0.15, poll_interval=0.05,
        )
        assert res_failed["ok"] is False and res_failed["error"] == "startup_failed"
        assert "bind failed" in res_failed["detail"]

        # 5. Replacement "running" -> ok & ready
        (home / "gateway_state.json").write_text(json.dumps({
            "pid": new_gw.pid, "create_time": new_birth, "gateway_state": "running",
        }), encoding="utf-8")
        res_ready = pm._wait_for_restart_readiness(
            home=home, old_rec=old_rec, exit_timeout=0.5, wait_timeout=0.5, poll_interval=0.05,
        )
        assert res_ready["ok"] is True and res_ready["ready"] is True
        assert res_ready["new_pid"] == new_gw.pid
    finally:
        for p in (old_gw, new_gw):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)


def test_shared_mcp_gateway_scoped_only_when_gateway_owned(monkeypatch, tmp_path):
    from tools.mcp.transport import MCPServerTransportMixin

    home = _setup_home(monkeypatch, tmp_path)
    child1 = _spawn_sleeper()
    child2 = _spawn_sleeper()
    try:
        class _DummyMCP(MCPServerTransportMixin):
            name = "rea"
            _config = {"ownership_mode": "shared"}
            _single_instance = False

        dummy = _DummyMCP()

        # Non-gateway owner -> session-scoped
        monkeypatch.setattr("tools.mcp.transport._is_verified_gateway_owner", lambda: False)
        dummy._track_spawned_children({child1.pid})
        # Gateway owner -> gateway-scoped
        monkeypatch.setattr("tools.mcp.transport._is_verified_gateway_owner", lambda: True)
        dummy._track_spawned_children({child2.pid})

        entries = json.loads((home / pi.LEDGER_FILENAME).read_text(encoding="utf-8"))
        by_pid = {e["pid"]: e for e in entries}
        assert by_pid[child1.pid]["lifecycle_policy"] == "session-scoped"
        assert by_pid[child2.pid]["lifecycle_policy"] == "gateway-scoped"
    finally:
        for p in (child1, child2):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)
