"""Retrieval over knowledge bases (Stage 9).

`POST /retrieval/search` returns ranked, traceable evidence. `POST /retrieval/debug`
returns the same plus every seed, traversed edge and scored candidate.
`GET /retrieval/config` reports the frozen fusion and the limits.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app import access
from app import schemas as S
from app.auth import Principal, authenticate, require_admin
from app.dependencies import get_ingestion, require_debug_routes
from app.ingestion.embedding import EmbeddingMismatch
from app.ingestion.service import IngestionService
from app.retrieval import engine, fusion
from app.retrieval.backends import KBBackend

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


class RetrievalIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    kb_id: Optional[str] = Field(default=None, description="knowledge base id; omitted means the default KB")
    mode: Literal["vector", "graph", "hybrid"] = "hybrid"
    top_k: int = Field(default=fusion.FROZEN.top_k, ge=1, le=engine.MAX_TOP_K)
    seed_k: int = Field(default=fusion.FROZEN.seed_k, ge=1, le=engine.MAX_TOP_K)
    max_depth: int = Field(default=fusion.FROZEN.max_depth, ge=0, le=engine.MAX_DEPTH)
    max_nodes: int = Field(default=fusion.FROZEN.max_nodes, ge=1, le=5000)
    max_edges_per_node: int = Field(default=fusion.FROZEN.max_edges_per_node, ge=1, le=1000)
    document_ids: Optional[List[str]] = Field(default=None, description="restrict to these documents")
    verified_only: bool = Field(default=False, description="traverse only relations verified in their evidence")
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="0.5 skips co-mention links (0.3)")
    exact_ids: bool = True


def _run(body: RetrievalIn, svc: IngestionService, principal: Principal, debug: bool) -> Dict[str, Any]:
    # the caller must be able to read the knowledge base (app/access.py); document_ids outside it are ignored
    kb = access.default_kb(svc, principal) if body.kb_id is None else access.kb(svc, principal, body.kb_id)
    backend = KBBackend(svc, kb["id"], body.document_ids, body.verified_only, body.min_confidence)
    request = engine.Request(
        query=body.query,
        mode=body.mode,
        top_k=body.top_k,
        seed_k=body.seed_k,
        max_depth=body.max_depth,
        max_nodes=body.max_nodes,
        max_edges_per_node=body.max_edges_per_node,
        exact_ids=body.exact_ids,
    )
    try:
        result = engine.ENGINE.run(backend, request, debug=debug)
    except EmbeddingMismatch as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if body.document_ids is not None:
        missing = sorted(set(body.document_ids) - set(backend.document_ids))
        if missing:
            result["warnings"].append(f"not searched (not in this knowledge base or not completed): {missing}")
    result["kb_id"] = kb["id"]
    result["filters"] = {
        "document_ids": backend.document_ids if backend.filtered else None,
        "verified_only": body.verified_only,
        "min_confidence": body.min_confidence,
    }
    return result


@router.post("/search", response_model=S.RetrievalOut, responses=S.error_responses(400, 404, 409))
def search(
    body: RetrievalIn, svc: IngestionService = Depends(get_ingestion), principal: Principal = Depends(authenticate)
) -> Dict[str, Any]:
    return _run(body, svc, principal, debug=False)


@router.post("/debug", dependencies=[Depends(require_debug_routes), Depends(require_admin)])
def debug(
    body: RetrievalIn, svc: IngestionService = Depends(get_ingestion), principal: Principal = Depends(authenticate)
) -> Dict[str, Any]:
    return _run(body, svc, principal, debug=True)


@router.get("/config")
def config() -> Dict[str, Any]:
    return {
        "default": fusion.FROZEN.as_dict(),
        "modes": list(engine.MODES),
        "limits": {"top_k": engine.MAX_TOP_K, "max_depth": engine.MAX_DEPTH},
        "source": "experiment_frozen_retrieval_config.json (Phase 1), re-implemented in app/retrieval/fusion.py",
    }
