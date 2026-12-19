"""Operational metrics (Stage 16): what an operator watches and alerts on.

`GET /v1/admin/metrics` returns a snapshot as JSON, or in the Prometheus text format
with `?format=prometheus`. It covers:

  requests    counts by route group and status class since start, and latency
              p50/p95 over the last five minutes (route groups, never raw paths)
  model       calls, tokens, errors and mean latency per provider (app.llm.providers.USAGE)
  ingestion   jobs by status, failures in the last 24 hours, the oldest waiting job
  storage     bytes under each store, free disk space where the data lives
  process     uptime, memory, CPU, threads
  backups     the newest backup and its age (BACKUP_DIR)

No question, answer or document text is recorded here.
"""

from __future__ import annotations

import os
import re
import shutil
import threading
import time
from bisect import insort
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

WINDOW_S = 300
GROUPS = (
    ("answers", re.compile(r"^/v1/(answers|kb/[^/]+/ask)")),
    ("documents", re.compile(r"^/v1/(documents|knowledge-bases/[^/]+/documents)")),
    ("search", re.compile(r"^/v1/retrieval/")),
    ("auth", re.compile(r"^/v1/auth/")),
    ("health", re.compile(r"^/(health|ready)$")),
    ("api", re.compile(r"^/v1/")),
)
STARTED = time.time()


def route_group(path: str) -> str:
    for name, pattern in GROUPS:
        if pattern.match(path):
            return name
    return "other"


class RequestStats:
    """Thread-safe request counters plus a five-minute window of latencies per route group."""

    def __init__(self, window_s: float = WINDOW_S, max_samples: int = 5000):
        self._lock = threading.Lock()
        self.window_s = window_s
        self.counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.recent: Dict[str, Deque[Tuple[float, float, bool]]] = defaultdict(lambda: deque(maxlen=max_samples))

    def record(self, path: str, status: int, seconds: float) -> None:
        group = route_group(path)
        with self._lock:
            self.counts[(group, f"{status // 100}xx")] += 1
            self.recent[group].append((time.time(), seconds, status >= 500))

    def snapshot(self) -> Dict[str, Any]:
        cutoff = time.time() - self.window_s
        with self._lock:
            counts = dict(self.counts)
            recent = {g: [(s, err) for t, s, err in q if t >= cutoff] for g, q in self.recent.items()}
        groups: Dict[str, Any] = {}
        for (group, status), n in sorted(counts.items()):
            groups.setdefault(group, {"total": {}, "window": {}})["total"][status] = n
        for group, values in recent.items():
            ordered: List[float] = []
            for v, _ in values:
                insort(ordered, v)
            groups.setdefault(group, {"total": {}, "window": {}})["window"] = {
                "requests": len(ordered),
                "server_errors": sum(err for _, err in values),
                "p50_ms": _pct(ordered, 0.50),
                "p95_ms": _pct(ordered, 0.95),
            }
        total = sum(counts.values())
        errors = sum(n for (_, status), n in counts.items() if status == "5xx")
        return {"total": total, "server_errors": errors, "window_s": self.window_s, "groups": groups}


def _pct(ordered: List[float], q: float) -> Optional[float]:
    if not ordered:
        return None
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))] * 1000, 1)


REQUESTS = RequestStats()

_size_cache: Dict[str, Tuple[float, int]] = {}


def dir_bytes(path: str, max_age_s: float = 60.0) -> int:
    """Bytes under a file or folder; cached for a minute so a scrape never walks a big tree often."""
    hit = _size_cache.get(path)
    if hit and time.time() - hit[0] < max_age_s:
        return hit[1]
    p = Path(path)
    if p.is_file():
        size = p.stat().st_size
    elif p.is_dir():
        size = 0
        for root, _dirs, files in os.walk(p):
            for name in files:
                try:
                    size += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    else:
        size = 0
    _size_cache[path] = (time.time(), size)
    return size


def ingestion_stats(db: Any) -> Dict[str, Any]:
    by_status = {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")}
    since = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(timespec="milliseconds")
    failed = db.one("SELECT COUNT(*) AS n FROM jobs WHERE status = 'failed' AND finished_at >= ?", (since,))
    oldest = db.one("SELECT MIN(created_at) AS at FROM jobs WHERE status = 'pending'")
    wait_s = None
    if oldest and oldest["at"]:
        wait_s = round((datetime.now(timezone.utc) - datetime.fromisoformat(oldest["at"])).total_seconds(), 1)
    return {
        "jobs": by_status,
        "failed_24h": failed["n"] if failed else 0,
        "oldest_pending_s": wait_s,
        "documents": db.one("SELECT COUNT(*) AS n FROM documents")["n"],
    }


def backup_stats(backup_dir: str) -> Dict[str, Any]:
    folder = Path(backup_dir)
    found = sorted(folder.glob("backup-*/manifest.json")) if folder.is_dir() else []
    if not found:
        return {"count": 0, "latest": None, "age_hours": None}
    latest = max(found, key=lambda p: p.stat().st_mtime)
    age = (time.time() - latest.stat().st_mtime) / 3600
    return {"count": len(found), "latest": latest.parent.name, "age_hours": round(age, 2)}


def process_stats() -> Dict[str, Any]:
    out: Dict[str, Any] = {"uptime_s": round(time.time() - STARTED), "threads": threading.active_count()}
    try:
        import psutil

        proc = psutil.Process()
        out.update(rss_mb=round(proc.memory_info().rss / 2**20, 1), cpu_percent=proc.cpu_percent(interval=None))
    except Exception:  # noqa: BLE001 - psutil is optional; the rest still reports
        pass
    return out


def _db_file(db: Any) -> str:
    from app.storage.db import sqlite_path

    path = sqlite_path(getattr(db, "url", "sqlite:///:memory:"))
    return "" if path == ":memory:" else path


def snapshot(svc: Any, settings: Any) -> Dict[str, Any]:
    from app.llm import providers

    stores = {
        "metadata_db": _db_file(svc.repos.db),
        "kb_store": settings.kb_store_dir,
        "uploads": settings.upload_dir,
    }
    data_root = Path(settings.kb_store_dir).parent
    try:
        disk = shutil.disk_usage(data_root)
        disk_info = {
            "path": str(data_root),
            "free_gb": round(disk.free / 2**30, 2),
            "used_percent": round(100 * (disk.total - disk.free) / disk.total, 1),
        }
    except OSError:
        disk_info = {"path": str(data_root), "free_gb": None, "used_percent": None}
    usage = providers.USAGE.snapshot()
    return {
        "env": settings.app_env,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requests": REQUESTS.snapshot(),
        "model": usage,
        "ingestion": ingestion_stats(svc.repos.db),
        "storage": {"bytes": {k: dir_bytes(v) for k, v in stores.items() if v}, "disk": disk_info},
        "process": process_stats(),
        "backups": backup_stats(settings.backup_dir),
    }


def _line(name: str, value: Any, labels: Optional[Dict[str, str]] = None) -> Optional[str]:
    if value is None:
        return None
    label = ",".join(f'{k}="{v}"' for k, v in (labels or {}).items())
    return f"hrr_{name}{{{label}}} {value}" if label else f"hrr_{name} {value}"


def prometheus(snap: Dict[str, Any]) -> str:
    """The snapshot in the Prometheus text exposition format (gauges and counters, prefix hrr_)."""
    lines: List[Optional[str]] = []
    for group, data in snap["requests"]["groups"].items():
        for status, n in data["total"].items():
            lines.append(_line("requests_total", n, {"group": group, "status": status}))
        window = data.get("window") or {}
        lines.append(_line("request_window_server_errors", window.get("server_errors"), {"group": group}))
        for key in ("p50_ms", "p95_ms"):
            lines.append(_line(f"request_latency_{key}", window.get(key), {"group": group}))
    for row in snap["model"]["providers"]:
        labels = {"provider": row["provider"], "model": row["model"]}
        lines.append(_line("model_calls_total", row["calls"], labels))
        lines.append(_line("model_input_tokens_total", row["input_tokens"], labels))
        lines.append(_line("model_output_tokens_total", row["output_tokens"], labels))
        for kind, n in row["errors"].items():
            lines.append(_line("model_errors_total", n, {**labels, "kind": kind}))
    ing = snap["ingestion"]
    for status, n in ing["jobs"].items():
        lines.append(_line("ingestion_jobs", n, {"status": status}))
    lines.append(_line("ingestion_failed_24h", ing["failed_24h"]))
    lines.append(_line("ingestion_oldest_pending_seconds", ing["oldest_pending_s"]))
    lines.append(_line("documents", ing["documents"]))
    for store, n in snap["storage"]["bytes"].items():
        lines.append(_line("storage_bytes", n, {"store": store}))
    lines.append(_line("disk_free_gb", snap["storage"]["disk"]["free_gb"]))
    lines.append(_line("disk_used_percent", snap["storage"]["disk"]["used_percent"]))
    proc = snap["process"]
    lines.append(_line("uptime_seconds", proc["uptime_s"]))
    lines.append(_line("process_rss_mb", proc.get("rss_mb")))
    lines.append(_line("backup_age_hours", snap["backups"]["age_hours"]))
    lines.append(_line("backups", snap["backups"]["count"]))
    return "\n".join(line for line in lines if line) + "\n"
