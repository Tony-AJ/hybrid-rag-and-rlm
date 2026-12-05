"""Knowledge bases, documents and ingestion jobs (Stage 8).

Uploads return 202 with a job; the in-process worker processes it (ADR-0004) and
`GET /jobs/{id}` or `GET /documents/{id}` report progress. A re-upload of the same
content into the same knowledge base returns the existing document (200,
`duplicate: true`) instead of creating a copy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.dependencies import get_ingestion
from app.ingestion.service import Conflict, IngestionService, NotFound
from app.ingestion.validation import UploadRejected

router = APIRouter(tags=["ingestion"])


class KnowledgeBaseIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=1000)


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


@router.post("/knowledge-bases", status_code=201)
def create_kb(body: KnowledgeBaseIn, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    return _errors(lambda: svc.create_kb(body.name, body.description))


@router.get("/knowledge-bases")
def list_kbs(svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    kbs = [{**kb, "stats": svc.repos.kbs.stats(kb["id"])} for kb in svc.repos.kbs.list()]
    return {"count": len(kbs), "knowledge_bases": kbs}


@router.get("/knowledge-bases/{kb_id}")
def get_kb(kb_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    kb = _errors(lambda: svc.kb(kb_id))
    return {**kb, "stats": {**svc.repos.kbs.stats(kb_id), "vectors": svc.vectors.count(kb_id)}}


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


@router.post("/documents", status_code=202)
async def upload(
    file: UploadFile = File(...), kb_id: Optional[str] = Form(None), svc: IngestionService = Depends(get_ingestion)
):
    data = await file.read(svc.max_upload_bytes + 1)
    doc, job, duplicate = _errors(lambda: svc.upload(file.filename or "", data, kb_id))
    body = {"document": doc, "job": job, "duplicate": duplicate}
    return JSONResponse(body, status_code=200 if duplicate else 202)


@router.get("/documents")
def list_documents(kb_id: Optional[str] = None, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    docs = svc.repos.documents.list(kb_id)
    for doc in docs:
        doc["stale"] = svc.stale(doc) if doc["status"] == "completed" else []
    return {"count": len(docs), "documents": docs}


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


@router.get("/jobs/{job_id}")
def get_job(job_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    job = svc.repos.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return job
