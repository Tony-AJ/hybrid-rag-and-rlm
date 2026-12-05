"""Who is calling, and what this server offers (Stage 12: the UI shapes itself from it)."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.auth import Principal, authenticate
from app.config import get_settings

router = APIRouter(tags=["session"])


@router.get("/me")
def me(principal: Principal = Depends(authenticate)) -> Dict[str, Any]:
    settings = get_settings()
    return {
        "id": principal.id,
        "name": principal.name,
        "role": principal.role,
        "kind": principal.kind,
        "server": {
            "env": settings.app_env,
            "auth_enabled": settings.auth_enabled,
            "debug_routes": settings.enable_debug_routes and principal.is_admin,
            "research_routes": settings.enable_research_routes and principal.is_admin,
            "verifier_enabled": settings.verifier_enabled,
            "llm_provider": settings.llm_provider,
            "max_upload_mb": settings.max_upload_mb,
        },
    }
