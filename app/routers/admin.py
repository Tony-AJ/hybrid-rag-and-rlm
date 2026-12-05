"""API key management (Stage 11 step 4). Admin only.

`POST /admin/api-keys` returns the new key once; only its SHA-256 is stored.
`GET /admin/api-keys` lists keys without secrets. `DELETE /admin/api-keys/{id}`
revokes a key; it is refused from the next request on.
"""

from __future__ import annotations

from typing import Any, Dict, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from app.auth import new_key, require_admin
from app.dependencies import get_ingestion
from app.ingestion.service import IngestionService

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


class ApiKeyIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    role: Literal["admin", "user"] = "user"


@router.post("/api-keys", status_code=201)
def create_key(body: ApiKeyIn, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    key = new_key()
    row = svc.repos.api_keys.create(body.name.strip(), body.role, key)
    return {**row, "key": key, "note": "store this key now; it is not shown again"}


@router.get("/api-keys")
def list_keys(
    limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), svc: IngestionService = Depends(get_ingestion)
) -> Dict[str, Any]:
    page = svc.repos.api_keys.list(limit, offset)
    return {"total": page["total"], "limit": limit, "offset": offset, "api_keys": page["items"]}


@router.delete("/api-keys/{key_id}")
def revoke_key(key_id: str, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    if svc.repos.api_keys.get(key_id) is None:
        raise HTTPException(status_code=404, detail=f"no API key {key_id}")
    return svc.repos.api_keys.revoke(key_id)
