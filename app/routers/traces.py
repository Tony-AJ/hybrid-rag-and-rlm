"""Answer traces (Stage 10 step 6). Developer-only: off in prod unless ENABLE_DEBUG_ROUTES.

`GET /traces` lists answers newest first (summary columns); `GET /traces/{id}` returns
one with every event, loop step, prompt, evidence id, check decision and citation.
A trace's id is the `answer_id` returned by `POST /answers`.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from app.auth import require_admin
from app.dependencies import get_ingestion, require_debug_routes
from app.ingestion.service import IngestionService

router = APIRouter(
    prefix="/traces", tags=["traces"], dependencies=[Depends(require_debug_routes), Depends(require_admin)]
)

Status = Literal["answered", "abstained", "corrected", "ambiguous", "conflict", "error"]


@router.get("")
def list_traces(
    kb_id: Optional[str] = None,
    status: Optional[Status] = None,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
) -> Dict[str, Any]:
    return {**svc.repos.traces.list(kb_id, status, limit, offset), "limit": limit, "offset": offset}


@router.get("/{trace_id}")
def get_trace(trace_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    trace = svc.repos.traces.get(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"no trace {trace_id}")
    return trace
