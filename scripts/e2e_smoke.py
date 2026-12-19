"""Browser smoke run of the Gloss app against an isolated backend (Stage 14 step 3).

    python scripts/e2e_smoke.py [--shots DIR] [--keep] [--video DIR]

Starts the API on :8000 with temporary data (auth on, the mock model, the ingestion
worker), creates one admin account through the API, starts the Vite dev server on
:3000 (which proxies /api to :8000), and runs Frontend/e2e/smoke.mjs with Playwright.
Needs Node with the `playwright` package (local or global: NODE_PATH is set to the
global npm root) and a Chromium (`npx playwright install chromium`).

Exit 0 when every step passed with no page error, console error or 5xx; the step list
and screenshots go to --shots.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "Frontend"
NPM = "npm.cmd" if os.name == "nt" else "npm"
DOC = b"""# Depot notes

## Kestrel Yard

Kestrel Yard opens at 06:00 and closes at 22:00.
Kestrel Yard is located in Alder Vale.
"""


def wait_for(url: str, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as res:
                if res.status < 500:
                    return
        except Exception:
            time.sleep(0.5)
    raise SystemExit(f"{url} did not come up in {timeout:.0f}s")


def call(method: str, url: str, body: dict, key: str) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        method=method,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=10) as res:
        return json.loads(res.read())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shots", default=None, help="folder for screenshots (default: a temporary folder)")
    parser.add_argument("--keep", action="store_true", help="keep the temporary data folder")
    parser.add_argument("--video", default=None, help="record the walk, slowed down, as DIR/gloss-demo.webm")
    args = parser.parse_args()

    data = Path(tempfile.mkdtemp(prefix="gloss-smoke-"))
    shots = Path(args.shots) if args.shots else data / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    doc = data / "depot-notes.md"
    doc.write_bytes(DOC)
    admin_key = "hrr_" + secrets.token_urlsafe(24)
    password = "Pw-" + secrets.token_urlsafe(16)  # must not contain the email name
    env = {
        **os.environ,
        "APP_ENV": "dev",
        "AUTH_ENABLED": "true",
        "ADMIN_API_KEY": admin_key,
        "LLM_PROVIDER": "mock",
        "DATABASE_URL": f"sqlite:///{(data / 'app.sqlite3').as_posix()}",
        "KB_STORE_DIR": str(data / "kb_chroma"),
        "UPLOAD_DIR": str(data / "uploads"),
        "VECTOR_DB_PATH": str(data / "research_chroma"),  # never the local research stores
        "GRAPH_DB_PATH": str(data / "research_graph.json"),
        "INGESTION_WORKER_ENABLED": "true",
        "ENABLE_RESEARCH_ROUTES": "false",
        "RATE_LIMIT_PER_MIN": "0",
        "RATE_LIMIT_MODEL_PER_MIN": "0",
        "LOG_LEVEL": "WARNING",
    }
    procs = []
    api_log = open(data / "api.log", "w")  # noqa: SIM115  (outlives this block: the server writes to it)
    web_log = open(data / "web.log", "w")  # noqa: SIM115
    try:
        api = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000"],
            cwd=ROOT,
            env=env,
            stdout=api_log,
            stderr=subprocess.STDOUT,
        )
        procs.append(api)
        wait_for("http://localhost:8000/health", 120)
        email = "smoke@example.test"
        call(
            "POST",
            "http://localhost:8000/v1/admin/users",
            {"email": email, "name": "Smoke Tester", "role": "admin", "password": password},
            admin_key,
        )
        web = subprocess.Popen(
            [NPM, "run", "dev", "--", "--port", "3000", "--strictPort"],
            cwd=FRONTEND,
            env={**os.environ, "VITE_API_URL": ""},
            stdout=web_log,
            stderr=subprocess.STDOUT,
        )
        procs.append(web)
        wait_for("http://localhost:3000/", 120)

        npm_root = subprocess.run([NPM, "root", "-g"], capture_output=True, text=True).stdout.strip()
        roots = (str(FRONTEND / "node_modules"), npm_root, os.path.join(npm_root, "@playwright", "cli", "node_modules"))
        node_path = os.pathsep.join(p for p in roots if p)
        run = subprocess.run(
            ["node", str(FRONTEND / "e2e" / "smoke.mjs")],
            cwd=FRONTEND,
            env={
                **os.environ,
                "NODE_PATH": node_path,
                "SMOKE_URL": "http://localhost:3000",
                "SMOKE_EMAIL": email,
                "SMOKE_PASSWORD": password,
                "SMOKE_SHOTS": str(shots),
                "SMOKE_DOC": str(doc),
                **({"SMOKE_VIDEO": str(Path(args.video).resolve())} if args.video else {}),
            },
            capture_output=True,
            text=True,
        )
        print(run.stdout)
        if run.stderr.strip():
            print(run.stderr[-3000:], file=sys.stderr)
        print(f"screenshots: {shots}")
        return run.returncode
    finally:
        for proc in reversed(procs):
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            else:
                proc.terminate()
        api_log.close()
        web_log.close()
        if args.keep or not args.shots:  # screenshots live inside the data folder unless --shots moved them
            print(f"data, logs and screenshots: {data}")
        else:
            shutil.rmtree(data, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
