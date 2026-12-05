"""Who is calling, and what this server offers (Stage 12: the UI shapes itself from it).

Stage 13 adds the caller's account (`user`, null for the anonymous and bootstrap
admins), their workspaces with their role in each, and the workspace where new
knowledge bases go by default.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends

from app import access
from app.auth import Principal, authenticate
from app.config import get_settings
from app.dependencies import get_ingestion
from app.ingestion.service import IngestionService

router = APIRouter(tags=["session"])


@router.get("/me")
def me(principal: Principal = Depends(authenticate), svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    settings = get_settings()
    user = svc.repos.users.get(principal.user_id) if principal.user_id else None
    if user:
        workspaces = svc.repos.workspaces.for_user(user["id"])
    else:
        workspaces = [{**w, "role": "owner"} for w in svc.repos.workspaces.list(500)["items"]]
    return {
        "id": principal.id,
        "name": principal.name,
        "role": principal.role,
        "kind": principal.kind,
        "user": user,
        "workspaces": workspaces,
        "default_workspace": access.default_workspace(svc, principal),
        "server": {
            "env": settings.app_env,
            "auth_enabled": settings.auth_enabled,
            "signup": settings.allow_signup,
            "debug_routes": settings.enable_debug_routes and principal.is_admin,
            "research_routes": settings.enable_research_routes and principal.is_admin,
            "verifier_enabled": settings.verifier_enabled,
            "llm_provider": settings.llm_provider,
            "max_upload_mb": settings.max_upload_mb,
        },
    }
