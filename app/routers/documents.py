"""Knowledge bases, documents and ingestion jobs (Stages 8 and 11).

Knowledge bases: create, list (paged), get, update (name, description, answer
settings), delete (documents, files, vectors, graph and traces with it).

Uploads return 202 with a job; the in-process worker processes it (ADR-0004) and
`GET /jobs/{id}` or `GET /documents/{id}` report progress. A re-upload of the same
content into the same knowledge base returns the existing document (200,
`duplicate: true`) instead of creating a copy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app import schemas as S
from app.dependencies import get_ingestion
from app.ingestion.service import Conflict, IngestionService, NotFound
from app.ingestion.validation import UploadRejected

router = APIRouter(tags=["ingestion"])


class KBSettings(BaseModel):
    """Answer defaults for one knowledge base; a request's own values win. Omitted: server settings."""

    model_config = ConfigDict(extra="forbid")

    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    verified_only: Optional[bool] = None
    max_steps: Optional[int] = Field(default=None, ge=1, le=10)
    max_retrievals: Optional[int] = Field(default=None, ge=1, le=10)
    verify: Optional[bool] = None
    relation_verify: Optional[bool] = None


class KnowledgeBaseIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=1000)
    settings: KBSettings = Field(default_factory=KBSettings)


class KnowledgeBasePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    description: Optional[str] = Field(default=None, max_length=1000)
    settings: Optional[KBSettings] = Field(default=None, description="replaces the stored settings")


def _errors(fn):
    try:
        return fn()
    except NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Conflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except UploadRejected as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


# ------------------------------------------------------------------ knowledge bases


def _settings(settings: Optional[KBSettings]) -> Optional[Dict[str, Any]]:
    return None if settings is None else settings.model_dump(exclude_none=True)


@router.post("/knowledge-bases", status_code=201, response_model=S.KnowledgeBaseOut, responses=S.error_responses(409))
def create_kb(body: KnowledgeBaseIn, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    return _errors(lambda: svc.create_kb(body.name, body.description, _settings(body.settings)))


@router.get("/knowledge-bases", response_model=S.KnowledgeBaseList)
def list_kbs(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
) -> Dict[str, Any]:
    kbs = [{**kb, "stats": svc.repos.kbs.stats(kb["id"])} for kb in svc.repos.kbs.list(limit, offset)]
    return {"count": len(kbs), "total": svc.repos.kbs.count(), "limit": limit, "offset": offset, "knowledge_bases": kbs}


@router.get("/knowledge-bases/{kb_id}", response_model=S.KnowledgeBaseOut, responses=S.error_responses(404))
def get_kb(kb_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    kb = _errors(lambda: svc.kb(kb_id))
    return {**kb, "stats": {**svc.repos.kbs.stats(kb_id), "vectors": svc.vectors.count(kb_id)}}


@router.patch("/knowledge-bases/{kb_id}", response_model=S.KnowledgeBaseOut, responses=S.error_responses(400, 404, 409))
def update_kb(kb_id: str, body: KnowledgeBasePatch, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    return _errors(lambda: svc.update_kb(kb_id, body.name, body.description, _settings(body.settings)))


@router.delete("/knowledge-bases/{kb_id}", response_model=S.KnowledgeBaseDeleted, responses=S.error_responses(404, 409))
def delete_kb(kb_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    return _errors(lambda: svc.delete_kb(kb_id))


@router.get("/knowledge-bases/{kb_id}/documents", response_model=S.DocumentList, responses=S.error_responses(404))
def kb_documents(
    kb_id: str,
    status: Optional[Literal["pending", "processing", "completed", "failed"]] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
) -> Dict[str, Any]:
    _errors(lambda: svc.kb(kb_id))
    return _documents(svc, kb_id, status, limit, offset)


def _documents(svc: IngestionService, kb_id, status, limit: int, offset: int) -> Dict[str, Any]:
    page = svc.repos.documents.page(kb_id, status, limit, offset)
    for doc in page["items"]:
        doc["stale"] = svc.stale(doc) if doc["status"] == "completed" else []
    return {
        "count": len(page["items"]),
        "total": page["total"],
        "limit": limit,
        "offset": offset,
        "documents": page["items"],
    }


@router.get("/knowledge-bases/{kb_id}/graph")
def kb_graph(
    kb_id: str,
    limit: int = Query(500, ge=1, le=5000),
    verified_only: bool = False,
    svc: IngestionService = Depends(get_ingestion),
) -> Dict[str, Any]:
    _errors(lambda: svc.kb(kb_id))
    relations = svc.repos.graph.relations(kb_id)
    if verified_only:
        relations = [r for r in relations if r["verification"] == "supported"]
    entities = svc.repos.graph.entities(kb_id)
    return {
        "entities": entities[:limit],
        "relations": relations[:limit],
        "totals": {"entities": len(entities), "relations": len(relations)},
    }


@router.get("/knowledge-bases/{kb_id}/lookup")
def lookup(
    kb_id: str, identifier: str = Query(min_length=1, max_length=100), svc: IngestionService = Depends(get_ingestion)
) -> Dict[str, Any]:
    """Exact-identifier index: chunks that state the identifier (TX-440, 2026/01)."""
    _errors(lambda: svc.kb(kb_id))
    chunks = svc.lookup(kb_id, identifier)
    return {"identifier": identifier, "count": len(chunks), "chunks": chunks}


# ------------------------------------------------------------------ documents


@router.post("/documents", status_code=202, response_model=S.UploadOut, responses=S.error_responses(404, 409, 413, 415))
async def upload(
    file: UploadFile = File(...), kb_id: Optional[str] = Form(None), svc: IngestionService = Depends(get_ingestion)
):
    data = await file.read(svc.max_upload_bytes + 1)
    doc, job, duplicate = _errors(lambda: svc.upload(file.filename or "", data, kb_id))
    body = {"document": doc, "job": job, "duplicate": duplicate}
    return JSONResponse(body, status_code=200 if duplicate else 202)


@router.get("/documents", response_model=S.DocumentList)
def list_documents(
    kb_id: Optional[str] = None,
    status: Optional[Literal["pending", "processing", "completed", "failed"]] = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
) -> Dict[str, Any]:
    return _documents(svc, kb_id, status, limit, offset)


@router.get("/documents/{doc_id}")
def get_document(doc_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    doc = _errors(lambda: svc.document(doc_id))
    stale = svc.stale(doc) if doc["status"] == "completed" else []
    return {**doc, "stale": stale, "jobs": svc.repos.jobs.for_document(doc_id)}


@router.get("/documents/{doc_id}/chunks")
def document_chunks(
    doc_id: str, with_relations: bool = True, svc: IngestionService = Depends(get_ingestion)
) -> Dict[str, Any]:
    chunks: List[Dict[str, Any]] = _errors(lambda: svc.chunks(doc_id, with_relations))
    return {"count": len(chunks), "chunks": chunks}


@router.get("/documents/{doc_id}/history")
def document_history(doc_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    _errors(lambda: svc.document(doc_id))
    return {"document_id": doc_id, "events": svc.repos.jobs.history(doc_id)}


@router.post("/documents/{doc_id}/retry", status_code=202)
def retry(doc_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    return {"job": _errors(lambda: svc.retry(doc_id))}


@router.post("/documents/{doc_id}/reingest", status_code=202)
def reingest(doc_id: str, force: bool = False, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    return {"job": _errors(lambda: svc.reingest(doc_id, force))}


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    return _errors(lambda: svc.delete(doc_id))


@router.get("/jobs/{job_id}", response_model=S.JobOut, responses=S.error_responses(404))
def get_job(job_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    job = svc.repos.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return job
