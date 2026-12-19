"""Liveness and readiness.

/health  the process is up and serving. No dependency is touched, so it is cheap
         and safe for a container liveness probe.
/ready   the app can serve real traffic: settings loaded, the retrieval service
         (embedding model, vector store, graph) built, the metadata database
         migrated, the ingestion worker alive (when enabled), and the storage
         paths writable. 503 with the failing checks otherwise.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app import dependencies
from app.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> Dict[str, Any]:
    settings = get_settings()
    # APP_VERSION is the release (the image's build argument), so a deploy or a rollback can be confirmed
    return {"status": "ok", "env": settings.app_env, "version": os.environ.get("APP_VERSION", "dev")}


def _writable(path: Path) -> bool:
    target = path if path.is_dir() else path.parent
    return target.exists() and os.access(target, os.W_OK)


@router.get("/ready")
def ready():
    settings = get_settings()
    checks: Dict[str, Dict[str, Any]] = {}

    service = dependencies.peek_service()
    if service is None:
        checks["service"] = {"ok": False, "detail": "retrieval service not built yet"}
    else:
        try:
            checks["service"] = {
                "ok": True,
                "graph_nodes": service.graph_db.graph.number_of_nodes(),
                "vector_docs": service.vector_db.count(),
            }
        except Exception as exc:  # a broken store must fail readiness, not crash it
            checks["service"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:200]}

    ingestion = dependencies._ingestion
    if ingestion is None:
        checks["metadata_db"] = {"ok": False, "detail": "ingestion service not built yet"}
    else:
        try:
            checks["metadata_db"] = {
                "ok": True,
                "schema_version": ingestion.repos.db.schema_version(),
                "jobs_waiting": ingestion.repos.jobs.pending_count(),
            }
        except Exception as exc:
            checks["metadata_db"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:200]}
    if settings.ingestion_worker_enabled:
        checks["ingestion_worker"] = {"ok": dependencies.worker_running()}

    for name, path in (
        ("kb_store", settings.kb_store_dir),
        ("vector_store", settings.vector_db_path),
        ("graph_store", settings.graph_db_path),
        ("upload_dir", settings.upload_dir),
    ):
        checks[name] = {"ok": _writable(Path(path))}

    ok = all(check["ok"] for check in checks.values())
    body = {"status": "ready" if ok else "not_ready", "env": settings.app_env, "checks": checks}
    return body if ok else JSONResponse(status_code=503, content=body)
