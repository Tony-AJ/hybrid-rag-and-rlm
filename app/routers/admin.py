"""Administration (Stage 11). Admin only.

Feedback review: `GET /admin/feedback` lists ratings and "unsupported answer"
reports with the question, answer, citations and trace id, plus totals;
`PATCH /admin/feedback/{id}` marks a report reviewed or dismissed with a note.

API keys:

`POST /admin/api-keys` returns the new key once; only its SHA-256 is stored.
`GET /admin/api-keys` lists keys without secrets. `DELETE /admin/api-keys/{id}`
revokes a key; it is refused from the next request on.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from app import schemas as S
from app.auth import Principal, new_key, require_admin
from app.dependencies import get_ingestion
from app.ingestion.service import IngestionService

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


class ApiKeyIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    role: Literal["admin", "user"] = "user"


@router.post("/api-keys", status_code=201, response_model=S.ApiKeyCreated)
def create_key(body: ApiKeyIn, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    key = new_key()
    row = svc.repos.api_keys.create(body.name.strip(), body.role, key)
    return {**row, "key": key, "note": "store this key now; it is not shown again"}


@router.get("/api-keys", response_model=S.ApiKeyList)
def list_keys(
    limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), svc: IngestionService = Depends(get_ingestion)
) -> Dict[str, Any]:
    page = svc.repos.api_keys.list(limit, offset)
    return {"total": page["total"], "limit": limit, "offset": offset, "api_keys": page["items"]}


@router.delete("/api-keys/{key_id}", response_model=S.ApiKeyOut, responses=S.error_responses(404))
def revoke_key(key_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    if svc.repos.api_keys.get(key_id) is None:
        raise HTTPException(status_code=404, detail=f"no API key {key_id}")
    return svc.repos.api_keys.revoke(key_id)


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["open", "reviewed", "dismissed"]
    note: str = Field(default="", max_length=2000)


@router.get("/feedback", response_model=S.FeedbackQueue)
def feedback_queue(
    kind: Optional[Literal["rating", "unsupported"]] = None,
    status: Optional[Literal["open", "reviewed", "dismissed", "recorded"]] = None,
    kb_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
) -> Dict[str, Any]:
    page = svc.repos.feedback.queue(kind, status, kb_id, limit, offset)
    return {
        "total": page["total"],
        "limit": limit,
        "offset": offset,
        "summary": svc.repos.feedback.summary(),
        "feedback": page["items"],
    }


@router.patch("/feedback/{feedback_id}", response_model=S.FeedbackOut, responses=S.error_responses(404, 409))
def review_feedback(
    feedback_id: str,
    body: ReviewIn,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(require_admin),
) -> Dict[str, Any]:
    item = svc.repos.feedback.get(feedback_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"no feedback {feedback_id}")
    if item["kind"] != "unsupported":
        raise HTTPException(status_code=409, detail="only unsupported-answer reports are reviewed")
    return svc.repos.feedback.review(feedback_id, body.status, body.note.strip(), principal.id)
