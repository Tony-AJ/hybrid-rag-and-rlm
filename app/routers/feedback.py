"""History and feedback (Stage 11 step 3).

- `GET /history`: the caller's questions and answers across conversations, newest first.
- `GET /messages/{id}`: one message with its full response and the caller's feedback.
- `POST /messages/{id}/feedback`: thumbs up or down (one rating per caller; a new one replaces it).
- `POST /messages/{id}/report`: "this answer is not supported by the sources", optionally naming the
  claim; it joins the admin review queue (`GET /admin/feedback`).

A user reaches only messages in their own conversations, in knowledge bases they can still read;
anything else is reported as missing.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from app import access
from app import schemas as S
from app.auth import Principal, authenticate, owner_filter
from app.dependencies import get_ingestion
from app.ingestion.service import IngestionService

router = APIRouter(tags=["history and feedback"])

AnswerStatus = Literal["answered", "abstained", "corrected", "ambiguous", "conflict"]


class RatingIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=1000)


class ReportIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comment: str = Field(default="", max_length=2000, description="what is wrong")
    claim: Optional[str] = Field(default=None, max_length=1000, description="the unsupported sentence, if one")


def _message(svc: IngestionService, message_id: str, principal: Principal) -> Dict[str, Any]:
    owner = owner_filter(principal)
    found = svc.repos.conversations.owner_of(message_id)
    kb = svc.repos.kbs.get(found["kb_id"]) if found else None
    if (
        found is None
        or (owner is not None and found["owner"] != owner)
        or kb is None
        or access.role_in(principal, kb["workspace_id"]) is None
    ):
        raise HTTPException(status_code=404, detail=f"no message {message_id}")
    return found


@router.get("/history", response_model=S.HistoryOut)
def history(
    kb_id: Optional[str] = None,
    status: Optional[AnswerStatus] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    scope = access.kb_ids(svc, principal)
    page = svc.repos.conversations.history(owner_filter(principal), kb_id, status, limit, offset, scope)
    return {"total": page["total"], "limit": limit, "offset": offset, "messages": page["items"]}


@router.get("/messages/{message_id}", response_model=S.MessageDetail, responses=S.error_responses(404))
def get_message(
    message_id: str, svc: IngestionService = Depends(get_ingestion), principal: Principal = Depends(authenticate)
) -> Dict[str, Any]:
    _message(svc, message_id, principal)
    message = svc.repos.conversations.message(message_id)
    return {**message, "feedback": svc.repos.feedback.for_message(message_id, owner_filter(principal))}


@router.post(
    "/messages/{message_id}/feedback", status_code=201, response_model=S.FeedbackOut, responses=S.error_responses(404)
)
def rate(
    message_id: str,
    body: RatingIn,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    message = _message(svc, message_id, principal)
    return svc.repos.feedback.rate(message, principal.id, body.rating, body.comment.strip())


@router.post(
    "/messages/{message_id}/report",
    status_code=201,
    response_model=S.FeedbackOut,
    responses=S.error_responses(404, 409),
)
def report(
    message_id: str,
    body: ReportIn,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    message = _message(svc, message_id, principal)
    if svc.repos.feedback.open_report(message_id, principal.id):
        raise HTTPException(status_code=409, detail="you already reported this answer; the report is open")
    claim = body.claim.strip() if body.claim else None
    return svc.repos.feedback.report(message, principal.id, body.comment.strip(), claim or None)
