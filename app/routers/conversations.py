"""Questions in conversations (Stage 11 step 2).

`POST /kb/{kb_id}/ask` answers one question in a conversation: it creates the
conversation when no `conversation_id` is given, adds earlier-question context to
follow-ups (`app.reasoning.conversation`), answers as `POST /answers` does, and
stores the message (question, answer, status, citations, model and usage).

With `"stream": true` the response is Server-Sent Events:

    event: progress   {"event": "search", "step": 1, "query": "...", "retrieved": 5}   (repeated)
    event: answer     the same JSON as the non-streamed response
    event: error      {"status": 429, "code": "...", "message": "..."}

Conversations can be listed (paged), read with their messages, renamed and deleted.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from typing import Any, Dict, Iterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app import access
from app import schemas as S
from app.auth import Principal, authenticate, limit_model_calls, owner_filter
from app.dependencies import get_ingestion, get_llm
from app.ingestion.service import IngestionService
from app.observability import STATUS_CODES, request_id_var
from app.reasoning import answers
from app.reasoning.checks import pipeline
from app.reasoning.conversation import contextualise
from app.routers.answers import AnswerIn, AnswerOptions, execute, prepare, resolve_kb

logger = logging.getLogger("app.conversations")
router = APIRouter(tags=["conversations"])

KEEPALIVE_S = 15.0
PROGRESS_FIELDS = ("stage", "step", "query", "status", "reason", "stop_reason", "abstained", "facts", "uncertain")


class AskIn(AnswerOptions):
    question: str = Field(min_length=1, max_length=answers.MAX_QUESTION_CHARS)
    conversation_id: Optional[str] = Field(default=None, description="omitted: a new conversation")
    stream: bool = Field(default=False, description="Server-Sent Events: progress, then the answer")


class ConversationPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)


def _conversation(svc: IngestionService, conversation_id: str, principal: Principal) -> Dict[str, Any]:
    """The conversation if the caller may see it: their own, in a knowledge base they can still read.

    Anything else is reported as missing.
    """
    conv = svc.repos.conversations.get(conversation_id)
    owner = owner_filter(principal)
    kb = svc.repos.kbs.get(conv["kb_id"]) if conv else None
    if (
        conv is None
        or (owner is not None and conv["owner"] != owner)
        or kb is None
        or access.role_in(principal, kb["workspace_id"]) is None
    ):
        raise HTTPException(status_code=404, detail=f"no conversation {conversation_id}")
    return conv


def _title(question: str) -> str:
    text = " ".join(question.split())
    return text if len(text) <= 80 else text[:79].rstrip() + "…"


def progress(entry: Dict[str, Any]) -> Dict[str, Any]:
    """A trace event as a client may see it: no prompts, no model output, no evidence text."""
    out: Dict[str, Any] = {"event": entry["event"], "t_ms": entry.get("t_ms")}
    for key in PROGRESS_FIELDS:
        if key in entry and isinstance(entry[key], (str, int, float, bool)):
            out[key] = entry[key]
    for key in ("retrieved", "new_evidence", "ids", "chunks"):
        if isinstance(entry.get(key), (list, tuple)):
            out[key] = len(entry[key])
    return out


def _store(
    svc: IngestionService,
    conv: Dict[str, Any],
    body: AskIn,
    effective: str,
    context_from: Optional[str],
    result: Dict[str, Any],
) -> Dict[str, Any]:
    usage = result.get("usage") or {}
    model = result.get("model") or {}
    return svc.repos.conversations.add_message(
        {
            "conversation_id": conv["id"],
            "kb_id": conv["kb_id"],
            "question": body.question,
            "effective_question": effective,
            "context_from": context_from,
            "answer": result["answer"],
            "status": result["status"],
            "reason": result.get("reason"),
            "response": {k: result.get(k) for k in answers.RESPONSE_FIELDS} | {"limits": result.get("limits")},
            "provider": model.get("provider"),
            "model": model.get("model"),
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "latency_ms": result.get("latency_ms"),
            "trace_id": result.get("answer_id"),
        }
    )


@router.post(
    "/kb/{kb_id}/ask",
    response_model=S.AskOut,
    responses={
        200: {"content": {"text/event-stream": {}}, "description": "JSON, or Server-Sent Events with stream=true"},
        **S.error_responses(404, 409, 413, 502, 503, 504),
    },
)
def ask(
    kb_id: str,
    body: AskIn,
    svc: IngestionService = Depends(get_ingestion),
    provider: Any = Depends(get_llm),
    principal: Principal = Depends(limit_model_calls),
):
    kb = resolve_kb(svc, kb_id, principal)
    if body.conversation_id is not None:
        conv = _conversation(svc, body.conversation_id, principal)
        if conv["kb_id"] != kb["id"]:
            raise HTTPException(status_code=409, detail="the conversation belongs to another knowledge base")
        earlier = svc.repos.conversations.recent_questions(conv["id"])
    else:
        conv, earlier = None, []
    question = body.question.strip()
    registry = pipeline.kb_context(svc, kb["id"]).registry
    effective, context_from = contextualise(question, earlier, registry, answers.MAX_QUESTION_CHARS)
    options = body.model_dump(exclude={"question", "conversation_id", "stream"})
    request = prepare(AnswerIn(question=question, kb_id=kb["id"], **options), svc, principal, effective)

    def finish(result: Dict[str, Any]) -> Dict[str, Any]:
        # A new conversation is created with its first stored message, so a failed answer leaves none behind.
        target = conv or svc.repos.conversations.create(kb["id"], _title(question), principal.id)
        message = _store(svc, target, body, effective, context_from, result)
        return {
            **result,
            "conversation_id": target["id"],
            "message_id": message["id"],
            "question": question,
            "effective_question": effective,
            "context_from": context_from,
        }

    if not body.stream:
        return finish(execute(svc, provider, request))
    return StreamingResponse(
        _stream(svc, provider, request, finish, request_id_var.get()),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _stream(svc, provider, request, finish, request_id: str) -> Iterator[str]:
    events: "queue.Queue[Optional[tuple]]" = queue.Queue()
    trace = answers.Trace(answers.new_id(), listener=lambda entry: events.put(("progress", progress(entry))))

    def work() -> None:
        try:
            events.put(("answer", finish(execute(svc, provider, request, trace, request_id))))
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else STATUS_CODES.get(exc.status_code, "error")
            code = STATUS_CODES.get(exc.status_code, "error")
            events.put(("error", {"status": exc.status_code, "code": code, "message": detail}))
        except Exception:  # noqa: BLE001 - reported to the client as a 500 event
            logger.exception("streamed answer failed", extra={"answer_id": trace.answer_id})
            events.put(("error", {"status": 500, "code": STATUS_CODES.get(500), "message": "internal server error"}))
        finally:
            events.put(None)

    threading.Thread(target=work, name=f"answer-{trace.answer_id[:8]}", daemon=True).start()
    yield _sse("start", {"answer_id": trace.answer_id, "request_id": request_id})
    while True:
        try:
            item = events.get(timeout=KEEPALIVE_S)
        except queue.Empty:
            yield ": keepalive\n\n"
            continue
        if item is None:
            return
        yield _sse(*item)


@router.get("/conversations", response_model=S.ConversationList)
def list_conversations(
    kb_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    page = svc.repos.conversations.list(kb_id, owner_filter(principal), limit, offset, access.kb_ids(svc, principal))
    return {"total": page["total"], "limit": limit, "offset": offset, "conversations": page["items"]}


@router.get("/conversations/{conversation_id}", response_model=S.ConversationDetail, responses=S.error_responses(404))
def get_conversation(
    conversation_id: str,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    conv = _conversation(svc, conversation_id, principal)
    page = svc.repos.conversations.messages(conversation_id, limit, offset)
    for message in page["items"]:  # the caller's own rating and reports, so a client can show them
        message["feedback"] = svc.repos.feedback.for_message(message["id"], principal.id)
    return {**conv, "messages": page["items"], "messages_total": page["total"], "limit": limit, "offset": offset}


@router.patch("/conversations/{conversation_id}", response_model=S.ConversationOut, responses=S.error_responses(404))
def rename_conversation(
    conversation_id: str,
    body: ConversationPatch,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    _conversation(svc, conversation_id, principal)
    return svc.repos.conversations.rename(conversation_id, body.title.strip() or "untitled")


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str, svc: IngestionService = Depends(get_ingestion), principal: Principal = Depends(authenticate)
) -> Dict[str, Any]:
    _conversation(svc, conversation_id, principal)
    return {"conversation_id": conversation_id, "messages_removed": svc.repos.conversations.delete(conversation_id)}
