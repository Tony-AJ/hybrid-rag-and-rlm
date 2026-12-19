"""Stage 16: operational metrics, online backups and the backup schedule."""

from __future__ import annotations

import dataclasses
import threading
import time

import pytest

from app import backup, metrics
from app.config import SettingsError, get_settings, load_settings
from app.routers import admin as admin_router
from tests.test_auth import BOOT, api, bearer, make_key  # noqa: F401  (fixture)
from tests.test_checks_kb import kb  # noqa: F401  (fixture used by `api`)


def ops_settings(svc, tmp_path, **extra):
    return dataclasses.replace(
        get_settings(),
        database_url=svc.repos.db.url,
        kb_store_dir=svc.vectors.root,
        upload_dir=str(svc.upload_dir),
        backup_dir=str(tmp_path / "backups"),
        **extra,
    )


@pytest.fixture
def ops(api, tmp_path, monkeypatch):  # noqa: F811
    http, svc, kb_id, _ = api
    settings = ops_settings(svc, tmp_path, backup_keep=2)
    monkeypatch.setattr(admin_router, "get_settings", lambda: settings)
    return http, svc, kb_id, settings


def test_route_groups_never_use_raw_paths():
    assert metrics.route_group("/v1/answers") == "answers"
    assert metrics.route_group("/v1/kb/kb_123/ask") == "answers"
    assert metrics.route_group("/v1/documents/doc_9") == "documents"
    assert metrics.route_group("/v1/retrieval/search") == "search"
    assert metrics.route_group("/ready") == "health"
    assert metrics.route_group("/v1/me") == "api" and metrics.route_group("/assets/x.js") == "other"


def test_request_stats_count_and_window():
    stats = metrics.RequestStats(window_s=60)
    for s in (0.1, 0.2, 0.3, 0.4):
        stats.record("/v1/answers", 200, s)
    stats.record("/v1/answers", 503, 1.0)
    snap = stats.snapshot()
    answers = snap["groups"]["answers"]
    assert answers["total"] == {"2xx": 4, "5xx": 1} and snap["server_errors"] == 1
    assert answers["window"]["requests"] == 5 and answers["window"]["p50_ms"] == 300.0
    assert answers["window"]["server_errors"] == 1
    assert answers["window"]["p95_ms"] == 1000.0


def test_metrics_are_admin_only_and_cover_operations(ops):
    http, svc, kb_id, _ = ops
    assert http.get("/v1/admin/metrics").status_code == 401
    user = make_key(http, "viewer-ops")["key"]
    assert http.get("/v1/admin/metrics", headers=bearer(user)).status_code == 403
    http.get("/v1/me", headers=bearer(BOOT))
    snap = http.get("/v1/admin/metrics", headers=bearer(BOOT)).json()
    assert snap["requests"]["total"] >= 1
    assert snap["ingestion"]["jobs"].get("completed", 0) >= 3 and snap["ingestion"]["failed_24h"] == 0
    assert snap["ingestion"]["documents"] >= 3
    assert snap["storage"]["bytes"]["metadata_db"] > 0 and snap["storage"]["bytes"]["uploads"] > 0
    assert snap["storage"]["disk"]["free_gb"] > 0
    assert snap["process"]["uptime_s"] >= 0 and "totals" in snap["model"]
    assert snap["backups"] == {"count": 0, "latest": None, "age_hours": None}


def test_metrics_in_prometheus_format(ops):
    http, *_ = ops
    http.get("/v1/me", headers=bearer(BOOT))
    res = http.get("/v1/admin/metrics?format=prometheus", headers=bearer(BOOT))
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/plain")
    text = res.text
    assert 'hrr_requests_total{group="api",status="2xx"}' in text
    assert 'hrr_ingestion_jobs{status="completed"}' in text and "hrr_disk_free_gb " in text
    assert "hrr_backup_age_hours" not in text  # no backup yet: the gauge is left out, not faked
    for line in text.strip().splitlines():
        assert line.startswith("hrr_") and len(line.rsplit(" ", 1)) == 2


def test_backup_api_takes_verifies_lists_and_prunes(ops):
    http, svc, kb_id, settings = ops
    names = []
    for label in ("one", "two", "three"):
        res = http.post("/v1/admin/backups", json={"label": label}, headers=bearer(BOOT))
        assert res.status_code == 201, res.text
        names.append(res.json()["name"])
        time.sleep(1.1)  # backup folders are named by the second
    out = res.json()
    assert out["counts"]["documents"] == 3 and out["pruned"] == [names[0]]
    listed = http.get("/v1/admin/backups", headers=bearer(BOOT)).json()
    assert [b["name"] for b in listed["backups"]] == [names[2], names[1]] and listed["keep"] == 2
    assert backup.verify(f"{settings.backup_dir}/{names[2]}")["counts"]["documents"] == 3
    snap = http.get("/v1/admin/metrics", headers=bearer(BOOT)).json()
    assert snap["backups"]["count"] == 2 and snap["backups"]["latest"] == names[2]
    events = http.get("/v1/admin/audit", headers=bearer(BOOT)).json()["events"]
    assert any(e["action"] == "backup.create" for e in events)
    bad = http.post("/v1/admin/backups", json={"label": "../x"}, headers=bearer(BOOT))
    assert bad.status_code == 422


def test_backup_waits_for_the_document_being_processed(kb, tmp_path):  # noqa: F811
    svc, kb_id, _ = kb
    settings = ops_settings(svc, tmp_path, backup_keep=0)
    svc.upload("late.md", b"# Late\n\nThe Fenwick depot has 9 bays.\n", kb_id)
    order = []
    entered = threading.Event()
    real_process = svc.process

    def slow_process(job):
        entered.set()
        time.sleep(0.5)
        real_process(job)
        order.append("processed")

    svc.process = slow_process
    worker = threading.Thread(target=svc.run_next)
    worker.start()
    entered.wait(5)
    out = backup.take(svc, settings, "during")
    order.append("backup")
    worker.join()
    assert order == ["processed", "backup"]
    assert out["counts"]["documents"] == 4  # the backup saw the finished document, not a half-written one


def test_scheduler_takes_backups_on_its_interval(kb, tmp_path):  # noqa: F811
    svc, _, _ = kb
    settings = ops_settings(svc, tmp_path, backup_interval_hours=0.3 / 3600, backup_keep=1)
    sched = backup.Scheduler(svc, settings)
    sched.start()
    try:
        deadline = time.time() + 10
        while sched.last is None and time.time() < deadline:
            time.sleep(0.1)
    finally:
        sched.stop()
    assert sched.last and sched.last["name"].endswith("-scheduled")
    assert len(backup.list_backups(settings.backup_dir)) == 1
    off = backup.Scheduler(svc, ops_settings(svc, tmp_path, backup_interval_hours=0))
    off.start()
    assert off._thread is None


def test_backup_settings_are_validated():
    with pytest.raises(SettingsError, match="BACKUP_INTERVAL_HOURS and BACKUP_KEEP"):
        load_settings({"APP_ENV": "test", "BACKUP_KEEP": "-1"})
    assert load_settings({"APP_ENV": "test", "BACKUP_INTERVAL_HOURS": "6"}).backup_interval_hours == 6.0


def monitor_args(**overrides):
    import argparse
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("monitor", Path(__file__).parents[1] / "scripts" / "monitor.py")
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    args = argparse.Namespace(
        min_free_gb=5.0,
        max_disk_percent=90.0,
        max_5xx=0,
        max_answer_p95_ms=30000,
        max_failed_jobs=0,
        max_pending_s=600,
        max_model_errors=5,
        max_rss_mb=1800,
        max_backup_age_hours=26,
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return monitor, args


def healthy_snapshot():
    return {
        "storage": {"disk": {"path": "/data", "free_gb": 40.0, "used_percent": 30.0}},
        "requests": {"window_s": 300, "groups": {"answers": {"window": {"server_errors": 0, "p95_ms": 9000.0}}}},
        "ingestion": {"failed_24h": 0, "oldest_pending_s": None, "documents": 12},
        "model": {"totals": {"errors": 0, "calls": 40}},
        "process": {"uptime_s": 1000, "rss_mb": 600.0},
        "backups": {"age_hours": 3.0},
    }


def test_monitor_is_quiet_when_healthy_and_alerts_on_each_rule():
    monitor, args = monitor_args()
    ready = {"status": "ready", "checks": {}}
    assert monitor.evaluate(ready, healthy_snapshot(), args, {}) == []

    snap = healthy_snapshot()
    snap["storage"]["disk"].update(free_gb=2.0, used_percent=97.0)
    snap["requests"]["groups"]["answers"]["window"].update(server_errors=3, p95_ms=45000.0)
    snap["ingestion"].update(failed_24h=2, oldest_pending_s=900.0)
    snap["model"]["totals"].update(errors=9)
    snap["process"]["rss_mb"] = 1900.0
    snap["backups"]["age_hours"] = 50.0
    alerts = monitor.evaluate(ready, snap, args, {"uptime_s": 500, "model_errors": 1, "model_calls": 30})
    levels = [lv for lv, _ in alerts]
    text = " | ".join(m for _, m in alerts)
    assert levels.count("critical") == 2 and levels.count("warning") == 7, alerts
    for fragment in ("disk free", "5xx", "p95", "failed", "waited", "8 model errors", "memory", "50.0 h old"):
        assert fragment in text

    down = monitor.evaluate({"status": "not_ready", "checks": {"metadata_db": {"ok": False}}}, None, args, {})
    assert down == [("critical", "API not ready (failing: metadata_db)"), ("critical", "metrics unavailable")]


def test_monitor_ignores_counters_from_before_a_restart():
    monitor, args = monitor_args(max_backup_age_hours=0)
    snap = healthy_snapshot()
    snap["backups"]["age_hours"] = None
    snap["process"]["uptime_s"] = 10  # restarted since the last check: counters started again
    assert monitor.evaluate({"status": "ready"}, snap, args, {"uptime_s": 5000, "model_errors": 0}) == []


def test_older_code_refuses_a_database_from_a_newer_release(tmp_path):
    from app.storage import db as dbmod

    url = f"sqlite:///{(tmp_path / 'app.sqlite3').as_posix()}"
    database = dbmod.Database(url)
    assert database.migrate() == len(dbmod.MIGRATIONS)
    database.execute("INSERT INTO schema_version VALUES (?, ?)", (len(dbmod.MIGRATIONS) + 1, "2027-01-01"))
    with pytest.raises(dbmod.SchemaTooNew, match="newer than this release"):
        dbmod.Database(url).migrate()


def test_health_reports_the_release(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    monkeypatch.setenv("APP_VERSION", "v9.9.9")
    assert TestClient(app).get("/health").json()["version"] == "v9.9.9"
