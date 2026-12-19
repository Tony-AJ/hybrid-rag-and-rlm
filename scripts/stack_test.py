"""Staging test of the container stack: deploy, smoke, restart, crash, backup, provider failure (Stage 16).

    python scripts/stack_test.py [--port 3100] [--keep] [--no-build]

Runs docker compose under its own project name (hybrid-rag-staging) with a generated env file:
auth on, debug routes off, the mock model, a random admin key. Nothing touches your .env or
the volumes of the main stack. Steps:

1. build and start; wait until both containers are healthy;
2. scripts/deploy_check.py through the frontend URL (upload, ask with citation, delete, auth);
3. upload a document, then `docker compose restart backend`: the document is still there;
4. crash: the API process is stopped from inside; the restart policy brings it back;
5. `down` and `up` again (containers recreated): data in the named volume survives;
6. an online backup through the API (POST /v1/admin/backups), verified inside the container;
   then the runbook's restore (stop, restore with `compose run`, start): a document added after
   the backup is gone and the rest is back; /health reports the release (APP_VERSION);
   scripts/monitor.py reports the stack healthy (ready, metrics, a fresh backup);
7. provider failure: the backend is recreated with an unreachable model server;
   deploy_check --expect-provider-failure (answers 503, search still works);
8. `down -v` removes the staging containers and volumes (unless --keep).

Results go to eval/results/stack_test.json. Exits 1 when a step fails.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "hybrid-rag-staging"


def compose(env: Dict[str, str], *args: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    cmd = ["docker", "compose", "-p", PROJECT, "-f", str(ROOT / "docker-compose.yml"), *args]
    return subprocess.run(cmd, cwd=ROOT, env=env, check=check, text=True, capture_output=capture)


def wait_healthy(env: Dict[str, str], base: str, timeout: float = 300) -> float:
    started = time.time()
    while time.time() - started < timeout:
        try:
            if httpx.get(base + "/api/ready", timeout=5).status_code == 200:
                return round(time.time() - started, 1)
        except httpx.HTTPError:
            pass
        time.sleep(2)
    compose(env, "logs", "--tail", "40", "backend", check=False)
    raise RuntimeError(f"stack not ready after {timeout:.0f} s")


def write_env(folder: Path, key: str, **extra: str) -> Path:
    lines = {
        "APP_ENV": "dev",  # prod refuses the mock model; everything prod forces is set here by hand
        "AUTH_ENABLED": "true",
        "ENABLE_DEBUG_ROUTES": "false",
        "LLM_PROVIDER": "mock",
        "ADMIN_API_KEY": key,
        "LOG_FORMAT": "json",
        **extra,
    }
    path = folder / "staging.env"
    path.write_text("".join(f"{k}={v}\n" for k, v in lines.items()), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=3100)
    parser.add_argument("--keep", action="store_true", help="leave the staging stack running")
    parser.add_argument("--no-build", action="store_true", help="use the images already built")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "results" / "stack_test.json")
    args = parser.parse_args()

    key = "stg-" + secrets.token_urlsafe(24)
    base = f"http://127.0.0.1:{args.port}"
    folder = Path(tempfile.mkdtemp(prefix="stack-test-"))
    env = {
        **os.environ,
        "ENV_FILE": str(write_env(folder, key)),
        "HTTP_PORT": str(args.port),
        "APP_VERSION": os.environ.get("APP_VERSION", "local"),
    }
    env["PUBLIC_ORIGIN"] = base
    h = {"Authorization": f"Bearer {key}"}
    steps: List[Dict[str, Any]] = []

    def step(name: str, fn) -> bool:
        started = time.perf_counter()
        try:
            detail = fn()
            ok = True
        except Exception as exc:  # noqa: BLE001
            detail, ok = f"{type(exc).__name__}: {exc}"[:400], False
        row = {"step": name, "ok": ok, "seconds": round(time.perf_counter() - started, 1), "detail": detail}
        steps.append(row)
        print(json.dumps(row), flush=True)
        return ok

    def smoke(*extra: str) -> Dict[str, Any]:
        res = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "deploy_check.py"), "--url", base, *extra],
            env={**env, "DEPLOY_CHECK_KEY": key},
            text=True,
            capture_output=True,
        )
        lines = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
        if res.returncode != 0:
            raise AssertionError([r for r in lines if not r.get("ok", True)] or res.stderr[-400:])
        return lines[-1]

    state: Dict[str, Any] = {}

    def seed() -> Dict[str, Any]:
        kb = httpx.post(base + "/api/v1/knowledge-bases", json={"name": "persist"}, headers=h, timeout=30).json()
        files = {"file": ("persist.md", b"# Persist\n\nThe Larch Road pumping station has 6 pumps.\n", "text/markdown")}
        doc = httpx.post(
            base + "/api/v1/documents", data={"kb_id": kb["id"]}, files=files, headers=h, timeout=60
        ).json()["document"]
        for _ in range(120):
            if httpx.get(f"{base}/api/v1/documents/{doc['id']}", headers=h, timeout=10).json()["status"] == "completed":
                break
            time.sleep(0.5)
        state.update(kb=kb["id"], doc=doc["id"])
        return {"document": doc["id"]}

    def still_there() -> Dict[str, Any]:
        got = httpx.get(f"{base}/api/v1/documents/{state['doc']}", headers=h, timeout=10)
        assert got.status_code == 200 and got.json()["status"] == "completed", got.text[:200]
        hits = httpx.post(
            base + "/api/v1/retrieval/search", json={"kb_id": state["kb"], "query": "Larch Road pumps"}, headers=h
        ).json()["evidence"]
        assert state["doc"] in {e["source"]["document_id"] for e in hits}, "document not searchable"
        return {"document": "present and searchable"}

    def restart() -> Dict[str, Any]:
        compose(env, "restart", "backend")
        took = wait_healthy(env, base)
        return {"ready_after_s": took, **still_there()}

    def crash() -> Dict[str, Any]:
        before = compose(env, "ps", "-q", "backend", capture=True).stdout.strip()
        count = lambda: int(  # noqa: E731
            subprocess.run(
                ["docker", "inspect", "-f", "{{.RestartCount}}", before], text=True, capture_output=True
            ).stdout.strip()
            or 0
        )
        restarts = count()
        # uvicorn is PID 1: SIGTERM ends it (as a crash or an OOM kill would); the policy restarts it
        compose(
            env, "exec", "-T", "backend", "python", "-c", "import os,signal; os.kill(1, signal.SIGTERM)", check=False
        )
        time.sleep(3)
        took = wait_healthy(env, base)
        assert count() > restarts, "restart policy did not restart the container"
        return {"restarted_by_policy": True, "ready_after_s": took, **still_there()}

    def recreate() -> Dict[str, Any]:
        compose(env, "down")
        compose(env, "up", "-d")
        took = wait_healthy(env, base)
        return {"ready_after_s": took, **still_there()}

    def backup() -> Dict[str, Any]:
        res = httpx.post(base + "/api/v1/admin/backups", json={"label": "stack-test"}, headers=h, timeout=120)
        assert res.status_code == 201, res.text[:300]
        name = res.json()["name"]
        state["backup"] = name
        verified = compose(
            env, "exec", "-T", "backend", "python", "scripts/backup.py", "verify", f"/backups/{name}", capture=True
        )
        assert verified.returncode == 0, verified.stdout[-300:]
        return {"backup": name, "verify": verified.stdout.strip()[-200:]}

    def restore() -> Dict[str, Any]:
        """The runbook's restore: a document added after the backup is gone, the earlier data is back."""
        name = state["backup"]
        files = {"file": ("after.md", b"# After\n\nThe Birch Lane reservoir holds 4 megalitres.\n", "text/markdown")}
        res = httpx.post(base + "/api/v1/documents", data={"kb_id": state["kb"]}, files=files, headers=h, timeout=60)
        after = res.json()["document"]["id"]
        compose(env, "stop", "backend")
        out = compose(
            env, "run", "--rm", "--no-deps", "backend", "python", "scripts/backup.py", "restore", f"/backups/{name}",
            "--force", capture=True,
        )  # fmt: skip
        assert out.returncode == 0, out.stderr[-300:]
        compose(env, "start", "backend")
        took = wait_healthy(env, base)
        gone = httpx.get(f"{base}/api/v1/documents/{after}", headers=h, timeout=10).status_code
        assert gone == 404, f"document added after the backup is still there ({gone})"
        return {"restored": name, "ready_after_s": took, "added_after_backup": "gone", **still_there()}

    def version() -> Dict[str, Any]:
        got = httpx.get(base + "/api/health", timeout=10).json()
        assert got["version"] == env["APP_VERSION"], got
        return {"version": got["version"]}

    def monitor() -> Dict[str, Any]:
        res = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "monitor.py"), "--url", base],
            env={**env, "MONITOR_KEY": key},
            text=True,
            capture_output=True,
        )
        report = json.loads(res.stdout)
        assert res.returncode == 0 and report["status"] == "ok", report
        return report["summary"]

    def provider_failure() -> Dict[str, Any]:
        env["ENV_FILE"] = str(
            write_env(folder, key, LLM_PROVIDER="ollama", LLM_BASE_URL="http://127.0.0.1:9", LLM_MAX_RETRIES="0")
        )
        compose(env, "up", "-d", "--force-recreate", "backend")
        wait_healthy(env, base)
        return smoke("--expect-provider-failure")

    try:
        ok = step("build", lambda: compose(env, "build", "-q") and "built") if not args.no_build else True
        ok = ok and step("start", lambda: (compose(env, "up", "-d"), {"ready_after_s": wait_healthy(env, base)})[1])
        ok = ok and step("smoke", smoke)
        ok = ok and step("seed", seed)
        ok = ok and step("restart", restart)
        ok = ok and step("crash", crash)
        ok = ok and step("recreate", recreate)
        ok = ok and step("backup", backup)
        ok = ok and step("restore", restore)
        ok = ok and step("version", version)
        ok = ok and step("monitor", monitor)
        ok = ok and step("provider_failure", provider_failure)
    finally:
        if not args.keep:
            compose(env, "down", "-v", check=False, capture=True)
    complete = bool(steps) and steps[-1]["step"] == "provider_failure"
    result = {"ok": complete and all(s["ok"] for s in steps), "steps": steps}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": result["ok"], "results": str(args.out)}))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
