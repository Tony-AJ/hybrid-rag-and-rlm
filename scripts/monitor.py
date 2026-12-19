"""Health and alert check for a running deployment (Stage 16). Run it every few minutes (cron, a
systemd timer, or an uptime service that runs commands).

    MONITOR_KEY=<admin key> python scripts/monitor.py --url https://gloss.example.org
    python scripts/monitor.py --url http://localhost:3000 --webhook https://hooks.slack.com/...

Reads /api/ready and /api/v1/admin/metrics and raises an alert when:

  critical  the API is not ready, metrics cannot be read, disk is nearly full
  warning   server errors in the last five minutes, slow answers (p95), failed or stuck
            ingestion jobs, model errors, high memory, no recent backup

Thresholds are flags (see --help). Prints one JSON report. Exit code: 0 ok, 1 warning,
2 critical. With --webhook (or ALERT_WEBHOOK_URL) any alert is also posted as
{"text": "..."}, which Slack, Mattermost and Discord-compatible incoming webhooks accept.
The report holds ids and numbers only, never document text or keys.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

Alert = Tuple[str, str]  # (level, message)


def evaluate(ready: Optional[Dict[str, Any]], snap: Optional[Dict[str, Any]], args: Any, previous: Dict) -> List[Alert]:
    alerts: List[Alert] = []
    if ready is None or ready.get("status") != "ready":
        failing = [k for k, v in (ready or {}).get("checks", {}).items() if not v.get("ok")]
        alerts.append(("critical", f"API not ready (failing: {', '.join(failing) or 'no answer'})"))
    if snap is None:
        alerts.append(("critical", "metrics unavailable"))
        return alerts

    disk = snap["storage"]["disk"]
    if disk.get("free_gb") is not None and disk["free_gb"] < args.min_free_gb:
        alerts.append(("critical", f"disk free {disk['free_gb']} GB < {args.min_free_gb} GB at {disk['path']}"))
    if disk.get("used_percent") is not None and disk["used_percent"] > args.max_disk_percent:
        alerts.append(("critical", f"disk {disk['used_percent']}% used > {args.max_disk_percent}%"))

    groups = snap["requests"]["groups"]
    errors = sum((g.get("window") or {}).get("server_errors", 0) for g in groups.values())
    if errors > args.max_5xx:
        alerts.append(("warning", f"{errors} server errors (5xx) in the last {snap['requests']['window_s']} s"))
    p95 = (groups.get("answers", {}).get("window") or {}).get("p95_ms")
    if p95 is not None and p95 > args.max_answer_p95_ms:
        alerts.append(("warning", f"answer latency p95 {p95:.0f} ms > {args.max_answer_p95_ms} ms"))

    ing = snap["ingestion"]
    if ing["failed_24h"] > args.max_failed_jobs:
        alerts.append(("warning", f"{ing['failed_24h']} ingestion jobs failed in 24 h"))
    if ing["oldest_pending_s"] is not None and ing["oldest_pending_s"] > args.max_pending_s:
        alerts.append(("warning", f"a document has waited {ing['oldest_pending_s']:.0f} s for ingestion"))

    errors_now = snap["model"]["totals"]["errors"]
    calls_now = snap["model"]["totals"]["calls"]
    if previous and snap["process"]["uptime_s"] >= previous.get("uptime_s", 0):
        new_errors = errors_now - previous.get("model_errors", 0)
        new_calls = calls_now - previous.get("model_calls", 0)
        if new_errors > args.max_model_errors:
            alerts.append(("warning", f"{new_errors} model errors since the last check ({new_calls} calls)"))

    rss = snap["process"].get("rss_mb")
    if rss is not None and rss > args.max_rss_mb:
        alerts.append(("warning", f"API memory {rss} MB > {args.max_rss_mb} MB"))

    if args.max_backup_age_hours > 0:
        age = snap["backups"]["age_hours"]
        if age is None:
            alerts.append(("warning", "no backup found"))
        elif age > args.max_backup_age_hours:
            alerts.append(("warning", f"newest backup is {age:.1f} h old > {args.max_backup_age_hours} h"))
    return alerts


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:3000", help="public base URL of the frontend")
    parser.add_argument("--api-prefix", default="/api")
    parser.add_argument("--key", default=os.environ.get("MONITOR_KEY", ""), help="admin key (or MONITOR_KEY)")
    parser.add_argument("--webhook", default=os.environ.get("ALERT_WEBHOOK_URL", ""))
    parser.add_argument("--state", type=Path, default=None, help="file that keeps counters between runs")
    parser.add_argument("--min-free-gb", type=float, default=5.0)
    parser.add_argument("--max-disk-percent", type=float, default=90.0)
    parser.add_argument("--max-5xx", type=int, default=0)
    parser.add_argument("--max-answer-p95-ms", type=float, default=30000)
    parser.add_argument("--max-failed-jobs", type=int, default=0)
    parser.add_argument("--max-pending-s", type=float, default=600)
    parser.add_argument("--max-model-errors", type=int, default=5)
    parser.add_argument("--max-rss-mb", type=float, default=1800)
    parser.add_argument("--max-backup-age-hours", type=float, default=26, help="0: do not check backups")
    args = parser.parse_args(argv)

    api = args.url.rstrip("/") + args.api_prefix
    ready = snap = None
    with httpx.Client(timeout=20) as client:
        try:
            ready = client.get(api + "/ready").json()
        except (httpx.HTTPError, ValueError):
            pass
        if args.key:
            try:
                res = client.get(api + "/v1/admin/metrics", headers={"Authorization": f"Bearer {args.key}"})
                snap = res.json() if res.status_code == 200 else None
            except (httpx.HTTPError, ValueError):
                pass

    previous: Dict[str, Any] = {}
    if args.state and args.state.is_file():
        previous = json.loads(args.state.read_text(encoding="utf-8"))
    alerts = evaluate(ready, snap, args, previous)
    if not args.key:
        alerts.append(("warning", "no MONITOR_KEY: only readiness was checked"))
    if args.state and snap:
        args.state.write_text(
            json.dumps(
                {
                    "uptime_s": snap["process"]["uptime_s"],
                    "model_errors": snap["model"]["totals"]["errors"],
                    "model_calls": snap["model"]["totals"]["calls"],
                }
            ),
            encoding="utf-8",
        )

    level = "critical" if any(a[0] == "critical" for a in alerts) else "warning" if alerts else "ok"
    report = {
        "status": level,
        "url": args.url,
        "alerts": [{"level": lv, "message": m} for lv, m in alerts],
        "summary": None
        if snap is None
        else {
            "documents": snap["ingestion"]["documents"],
            "requests": snap["requests"]["total"],
            "model_calls": snap["model"]["totals"]["calls"],
            "disk_free_gb": snap["storage"]["disk"]["free_gb"],
            "backup_age_hours": snap["backups"]["age_hours"],
        },
    }
    print(json.dumps(report))
    if alerts and args.webhook:
        text = f"[{level.upper()}] {args.url}\n" + "\n".join(f"- {lv}: {m}" for lv, m in alerts)
        try:
            httpx.post(args.webhook, json={"text": text}, timeout=10)
        except httpx.HTTPError as exc:
            print(json.dumps({"webhook_error": type(exc).__name__}), file=sys.stderr)
    return {"ok": 0, "warning": 1, "critical": 2}[level]


if __name__ == "__main__":
    sys.exit(main())
