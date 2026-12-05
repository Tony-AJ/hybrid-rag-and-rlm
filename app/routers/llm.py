"""Developer endpoints for the LLM provider layer (Stage 10 step 1)."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException

from app.auth import require_admin
from app.dependencies import get_llm, require_debug_routes
from app.llm import providers

router = APIRouter(prefix="/llm", tags=["llm"], dependencies=[Depends(require_debug_routes), Depends(require_admin)])


@router.get("/health")
def health() -> Dict[str, Any]:
    """Live check: the provider is reachable, the key is accepted and the model is listed."""
    try:
        provider = get_llm()
    except providers.LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"configured": provider.describe(), "health": provider.health()}


@router.get("/usage")
def usage() -> Dict[str, Any]:
    """Calls, tokens, latency and errors per provider and model since start."""
    return providers.USAGE.snapshot()
