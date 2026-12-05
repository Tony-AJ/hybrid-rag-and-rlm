"""Answers over a knowledge base (Stage 10).

`POST /answers` runs the bounded loop, the answer checks and the citations for one
question. Model failures become HTTP statuses the client can act on:

    429  rate limited or daily quota exhausted   (Retry-After when the provider gave one)
    504  the model timed out
    503  the model is unreachable or failing     (fallback included)
    502  the model answered in an unusable form
    413  question plus evidence exceed the model context (lower top_k)
    409  the knowledge base was embedded with another model
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app import access
from app import schemas as S
from app.auth import Principal, limit_model_calls
from app.config import get_settings
from app.dependencies import get_ingestion, get_llm
from app.ingestion.embedding import EmbeddingMismatch
from app.ingestion.service import IngestionService
from app.llm import providers
from app.observability import request_id_var
from app.reasoning import answers

logger = logging.getLogger("app.answers")
router = APIRouter(prefix="/answers", tags=["answers"])


class AnswerOptions(BaseModel):
    """Per-request answer options; omitted values come from the KB's settings, then the server's."""

    document_ids: Optional[List[str]] = Field(default=None, max_length=500, description="answer from these only")
    verified_only: Optional[bool] = Field(default=None, description="default: KB setting, else false")
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="default: KB setting, else 0.5")
    top_k: Optional[int] = Field(default=None, ge=1, le=20, description="default: KB setting, else 5")
    max_steps: Optional[int] = Field(default=None, ge=1, le=10, description="default RLM_MAX_STEPS")
    max_retrievals: Optional[int] = Field(default=None, ge=1, le=10, description="default RLM_MAX_RETRIEVALS")
    verify: Optional[bool] = Field(default=None, description="default VERIFIER_ENABLED")
    relation_verify: Optional[bool] = Field(default=None, description="default RELATION_VERIFY")


class AnswerIn(AnswerOptions):
    question: str = Field(min_length=1, max_length=answers.MAX_QUESTION_CHARS)
    kb_id: Optional[str] = Field(default=None, description="knowledge base id; omitted means the default KB")


def provider_error(exc: providers.LLMError) -> HTTPException:
    """The HTTP status and message for a model failure."""
    name = exc.provider or "the model provider"
    if isinstance(exc, providers.RateLimited):
        headers = None
        if exc.retry_after_s:
            headers = {"Retry-After": str(max(1, math.ceil(exc.retry_after_s)))}
        return HTTPException(429, f"{name} rate limit reached; retry later", headers=headers)
    if isinstance(exc, providers.QuotaExhausted):
        return HTTPException(429, f"{name} quota is exhausted; switch the API key or wait for the reset")
    if isinstance(exc, providers.ProviderTimeout):
        return HTTPException(504, f"{name} did not answer in time")
    if isinstance(exc, providers.ContextTooLong):
        return HTTPException(413, "the question and its evidence exceed the model context; lower top_k")
    if isinstance(exc, providers.MalformedResponse):
        return HTTPException(502, f"{name} returned an unusable response")
    return HTTPException(503, f"{name} is unavailable")


def store_trace(svc: IngestionService, row: Dict[str, Any]) -> bool:
    """Persist a trace when TRACE_STORE is on. A store failure never fails the answer."""
    settings = get_settings()
    if not settings.trace_store:
        return False
    try:
        svc.repos.traces.save(row, settings.trace_max_rows)
        return True
    except Exception:  # noqa: BLE001 - observability must not break answers
        logger.exception("trace not stored", extra={"answer_id": row.get("id")})
        return False


def resolve_kb(svc: IngestionService, kb_id: Optional[str], principal: Principal) -> Dict[str, Any]:
    """The knowledge base to answer from, if the caller may read it (app/access.py); None: the default one."""
    if kb_id is None:
        return access.default_kb(svc, principal)
    return access.kb(svc, principal, kb_id)


def prepare(
    body: AnswerIn, svc: IngestionService, principal: Principal, question: Optional[str] = None
) -> answers.AnswerRequest:
    """The answer request: the body's values, then the knowledge base's settings, then the server settings.

    `document_ids` outside the knowledge base are never searched (the answer's scope is the KB's documents).
    """
    kb = resolve_kb(svc, body.kb_id, principal)
    asked = {
        "verified_only": body.verified_only,
        "min_confidence": body.min_confidence,
        "top_k": body.top_k,
        "max_steps": body.max_steps,
        "max_retrievals": body.max_retrievals,
        "verify": body.verify,
        "relation_verify": body.relation_verify,
    }
    overrides = {**(kb.get("settings") or {}), **{k: v for k, v in asked.items() if v is not None}}
    try:
        return answers.request_from_settings(
            get_settings(),
            question=question if question is not None else body.question,
            kb_id=kb["id"],
            document_ids=body.document_ids,
            **overrides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def execute(
    svc: IngestionService,
    provider: Any,
    request: answers.AnswerRequest,
    trace: Optional[answers.Trace] = None,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Answer, store the trace, map model failures to HTTP statuses."""
    trace = trace or answers.Trace(answers.new_id())
    request_id = request_id if request_id is not None else request_id_var.get()
    try:
        result = answers.answer(svc, provider, request, trace)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EmbeddingMismatch as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except providers.LLMError as exc:
        logger.warning("answer failed: %s", exc.kind, extra={"answer_id": trace.answer_id, "provider": exc.provider})
        trace.log("failed", error=exc.kind, provider=exc.provider, message=str(exc)[:300])
        store_trace(svc, answers.trace_row(trace, request, error=exc.kind, request_id=request_id))
        raise provider_error(exc) from exc
    result["trace_stored"] = store_trace(svc, answers.trace_row(trace, request, result, request_id=request_id))
    return result


def run(body: AnswerIn, svc: IngestionService, provider: Any, principal: Principal) -> Dict[str, Any]:
    return execute(svc, provider, prepare(body, svc, principal))


@router.post(
    "",
    response_model=S.AnswerOut,
    responses=S.error_responses(404, 409, 413, 502, 503, 504),
)
def create_answer(
    body: AnswerIn,
    svc: IngestionService = Depends(get_ingestion),
    provider: Any = Depends(get_llm),
    principal: Principal = Depends(limit_model_calls),
) -> Dict[str, Any]:
    return run(body, svc, provider, principal)
