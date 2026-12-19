"""Stage 16: the container files stay consistent with the code they ship.

The full container run is scripts/stack_test.py (CI job `stack`); these checks are fast and
catch the drift that broke the old image (it did not copy a module the app imported).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

from app.config import Settings

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile.backend").read_text("utf-8")
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text("utf-8"))
NGINX = (ROOT / "nginx.conf").read_text("utf-8")
# Imported only by the research routes, which the image turns off (ENABLE_RESEARCH_ROUTES=false)
RESEARCH_ONLY = {ROOT / "app" / "routers" / "rlm.py", ROOT / "app" / "answer_checks.py"}


def local_imports(path: Path) -> set:
    names = set()
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return {n for n in names if (ROOT / n).is_dir() or (ROOT / f"{n}.py").is_file()}


def shipped_modules() -> set:
    todo, seen = ["app"], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        files = (ROOT / name).rglob("*.py") if (ROOT / name).is_dir() else [ROOT / f"{name}.py"]
        for f in files:
            if f not in RESEARCH_ONLY:
                todo.extend(local_imports(f) - seen)
    return seen


def test_image_copies_every_local_module_the_product_imports():
    copied = set(re.findall(r"^COPY (?:--\S+ )*(\S+?)/? ", DOCKERFILE, re.MULTILINE))
    missing = {m for m in shipped_modules() if m not in copied and f"{m}.py" not in copied}
    assert not missing, f"Dockerfile.backend does not copy {missing}"


def test_image_keeps_data_out_and_runs_unprivileged():
    copied = re.findall(r"^COPY (\S+)", DOCKERFILE, re.MULTILINE)
    assert not any(src.startswith(("vector_db", "db", "backups", ".env")) for src in copied)
    assert re.search(r"^USER app$", DOCKERFILE, re.MULTILINE)
    assert "ENABLE_RESEARCH_ROUTES=false" in DOCKERFILE and "APP_ENV=prod" in DOCKERFILE
    ignored = (ROOT / ".dockerignore").read_text("utf-8").split()
    assert {".env", "db/", "vector_db/", "backups/"} <= set(ignored)


def test_compose_persists_data_and_hides_the_api():
    backend, frontend = COMPOSE["services"]["backend"], COMPOSE["services"]["frontend"]
    assert "ports" not in backend, "the API is reached through the frontend proxy only"
    assert {"app-data:/data", "app-backups:/backups"} <= set(backend["volumes"])
    assert "/ready" in " ".join(backend["healthcheck"]["test"])
    assert backend["environment"]["ENABLE_RESEARCH_ROUTES"] == "false"
    assert backend["environment"]["DATABASE_URL"].startswith("sqlite:////data/")
    assert frontend["depends_on"]["backend"]["condition"] == "service_healthy"
    assert all(s["restart"] == "unless-stopped" for s in COMPOSE["services"].values())


def test_proxy_accepts_the_largest_upload_and_sends_security_headers():
    limit = int(re.search(r"client_max_body_size (\d+)M;", NGINX).group(1))
    assert limit > Settings().max_upload_mb
    for header in ("X-Content-Type-Options", "X-Frame-Options", "Content-Security-Policy", "Referrer-Policy"):
        assert f"add_header {header}" in NGINX
    assert "proxy_pass http://backend:8000/;" in NGINX and "listen 8080;" in NGINX


def test_schema_reference_matches_the_migrations():
    import subprocess
    import sys

    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "dump_schema.py"), "--check"], capture_output=True)
    assert res.returncode == 0, res.stderr.decode()
