import os

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"

# Fix: ChromaDB 0.5.x calls posthog.capture(id, event, props) with 3 positional args
# but posthog v7+ only accepts capture(event, **kwargs) — signature mismatch
# We disable telemetry AND replace capture to prevent the TypeError
import posthog

posthog.disabled = True
posthog.capture = lambda *args, **kwargs: None

import gc
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import observability
from app.accounts import audit
from app.auth import authenticate, require_admin
from app.backup import Scheduler as BackupScheduler
from app.config import get_settings
from app.dependencies import get_ingestion, get_service, start_worker, stop_worker
from app.retention import purge
from app.routers import (
    account,
    admin,
    answers,
    conversations,
    documents,
    edges,
    feedback,
    graph,
    health,
    llm,
    me,
    nodes,
    pdf,
    retrieval,
    search,
    stats,
    traces,
    workspaces,
)
from app.schemas import COMMON_ERRORS, error_responses

settings = get_settings()
observability.configure_logging(settings.log_level, settings.log_format)
logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load embedding model + Chroma once at startup so startup fails loudly
    # instead of the first burst of requests racing to build it.
    logger.info(
        "starting",
        extra={
            "env": settings.app_env,
            "research_routes": settings.enable_research_routes,
            "verifier_enabled": settings.verifier_enabled,
        },
    )
    get_service()
    ingestion = get_ingestion()
    try:  # retention (app/retention.py): what is past RETENTION_DAYS / AUDIT_RETENTION_DAYS goes at start
        purged = purge(ingestion.repos, settings.retention_days, settings.audit_retention_days)
        logger.info("retention purge", extra={f"removed_{k}": v for k, v in purged["removed"].items()})
    except Exception:  # noqa: BLE001 - a failed purge must not stop the server
        logger.exception("retention purge failed")
    if settings.ingestion_worker_enabled:
        start_worker()
    backups = BackupScheduler(ingestion, settings)  # BACKUP_INTERVAL_HOURS > 0 only (Stage 16)
    backups.start()
    # The model and stores are long-lived: move them out of the collector's reach so a
    # full collection does not pause requests for ~100 ms (measured in Stage 9).
    gc.collect()
    gc.freeze()
    logger.info("ready")
    yield
    backups.stop()
    stop_worker()


API_PREFIX = "/v1"

app = FastAPI(
    title="Hybrid RAG + RLM",
    version="1.0.0",
    description=(
        "Knowledge bases from your documents; hybrid retrieval; bounded reasoning with checked, cited answers. "
        "Product endpoints are under /v1. See docs/API.md."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials="*" not in settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)
observability.install(app, request_timeout_s=settings.request_timeout_s)

app.include_router(health.router)
# Phase 1 research store (one global graph and vector index, outside any workspace): admin only (Stage 13).
RESEARCH_GUARD = [Depends(require_admin)]
for research_router in (nodes.router, edges.router, search.router, pdf.router, graph.router, stats.router):
    app.include_router(research_router, dependencies=RESEARCH_GUARD)
# Product API, versioned under /v1 (Stage 11). The unversioned paths stay as
# deprecated aliases for existing clients: hidden from the OpenAPI schema and
# answered with `Deprecation: true` and a Link to the /v1 path.
PRODUCT_ROUTERS = (
    documents.router,
    retrieval.router,
    answers.router,
    conversations.router,
    feedback.router,
    traces.router,
    llm.router,
    me.router,
)
# Every product route authenticates the caller and applies the general rate limit (app/auth.py).
GUARD = [Depends(authenticate)]
for product_router in PRODUCT_ROUTERS:
    app.include_router(product_router, prefix=API_PREFIX, dependencies=GUARD, responses=COMMON_ERRORS)
for product_router in PRODUCT_ROUTERS:
    app.include_router(product_router, include_in_schema=False, dependencies=GUARD)
# Stage 13 routes exist under /v1 only (no unversioned aliases).
for v1_router in (account.router, workspaces.router):
    app.include_router(v1_router, prefix=API_PREFIX, dependencies=GUARD, responses=COMMON_ERRORS)
# Sign-in and sign-up take no credential; they have their own per-address limit (app/routers/account.py).
app.include_router(account.public, prefix=API_PREFIX, responses=COMMON_ERRORS)
app.include_router(
    admin.router, prefix=API_PREFIX, dependencies=GUARD, responses={**COMMON_ERRORS, **error_responses(403)}
)
LEGACY_PREFIXES = tuple(
    sorted({"/" + route.path.strip("/").split("/")[0] for r in PRODUCT_ROUTERS for route in r.routes})
)


@app.middleware("http")
async def legacy_paths(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if not path.startswith(API_PREFIX + "/") and path.startswith(LEGACY_PREFIXES):
        response.headers["Deprecation"] = "true"
        response.headers["Link"] = f'<{API_PREFIX}{path}>; rel="successor-version"'
    return response


@app.middleware("http")
async def audit_denials(request, call_next):
    """Every 401 and 403 on the API goes to the audit log (sign-in refusals are recorded by the route)."""
    response = await call_next(request)
    path = request.url.path
    if response.status_code in (401, 403) and not path.startswith(f"{API_PREFIX}/auth/"):
        try:
            svc = app.dependency_overrides.get(get_ingestion, get_ingestion)()
            audit(
                svc,
                request,
                "access.denied",
                "denied",
                principal=getattr(request.state, "principal", None),
                method=request.method,
                path=path[:200],
                status=response.status_code,
            )
        except Exception:  # noqa: BLE001 - the audit log never fails a response
            logging.getLogger("app.audit").exception("denial not audited")
    return response


if settings.enable_research_routes:
    # Benchmark-corpus RLM and experiment viewer. Imports the research code
    # (benchmark.py, rlm/), so it is only mounted when that code is present.
    from app.routers import rlm

    app.include_router(rlm.router, dependencies=RESEARCH_GUARD)


@app.get("/")
def root():
    return {"message": "Hybrid Retrieval System API is running"}
