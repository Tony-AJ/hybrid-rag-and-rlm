"""Workspaces and their members (Stage 13).

    GET    /workspaces                       the caller's workspaces with their role (admin: every workspace)
    POST   /workspaces                       a new workspace; the caller owns it
    GET    /workspaces/{id}                  a workspace and its members (members only)
    PATCH  /workspaces/{id}                  rename (owner)
    DELETE /workspaces/{id}                  delete an empty workspace (owner); not Shared, not a personal one
    PUT    /workspaces/{id}/members          add a user by email, or change a member's role (owner)
    DELETE /workspaces/{id}/members/{user}   remove a member (owner), or leave (the member)

A workspace keeps at least one owner. Membership changes are audited.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app import access
from app import schemas as S
from app.accounts import audit
from app.auth import Principal, authenticate
from app.dependencies import get_ingestion
from app.ingestion.service import IngestionService
from app.storage.db import SHARED_WORKSPACE

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


class WorkspaceIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)


class MemberIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: Optional[str] = Field(default=None, max_length=320, description="add or change the user with this email")
    user_id: Optional[str] = Field(default=None, max_length=64, description="or by id")
    role: S.WorkspaceRole = "viewer"


def _clean(name: str) -> str:
    name = " ".join(name.split())
    if not name:
        raise HTTPException(status_code=422, detail="enter a name")
    return name


def _detail(svc: IngestionService, ws: Dict[str, Any]) -> Dict[str, Any]:
    members = svc.repos.workspaces.members(ws["id"])
    return {
        **ws,
        "members": len(members),
        "knowledge_bases": svc.repos.kbs.count([ws["id"]]),
        "member_list": members,
    }


@router.get("", response_model=S.WorkspaceList)
def list_workspaces(svc: IngestionService = Depends(get_ingestion), principal: Principal = Depends(authenticate)):
    if principal.user_id:
        mine = svc.repos.workspaces.for_user(principal.user_id)
        if principal.is_admin:  # an admin also sees the workspaces they are not in
            seen = {w["id"] for w in mine}
            mine += [{**w, "role": "owner"} for w in svc.repos.workspaces.list(500)["items"] if w["id"] not in seen]
        return {"workspaces": mine}
    return {"workspaces": [{**w, "role": "owner"} for w in svc.repos.workspaces.list(500)["items"]]}


@router.post("", status_code=201, response_model=S.WorkspaceOut)
def create_workspace(
    body: WorkspaceIn,
    request: Request,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    ws = svc.repos.workspaces.create(_clean(body.name), principal.user_id)
    audit(svc, request, "workspace.create", target_type="workspace", target_id=ws["id"], workspace_id=ws["id"])
    return {**ws, "role": "owner", "members": 1 if principal.user_id else 0, "knowledge_bases": 0}


@router.get("/{workspace_id}", response_model=S.WorkspaceDetail, responses=S.error_responses(404))
def get_workspace(
    workspace_id: str, svc: IngestionService = Depends(get_ingestion), principal: Principal = Depends(authenticate)
) -> Dict[str, Any]:
    return _detail(svc, access.check_workspace(svc, principal, workspace_id))


@router.patch("/{workspace_id}", response_model=S.WorkspaceOut, responses=S.error_responses(403, 404))
def rename_workspace(
    workspace_id: str,
    body: WorkspaceIn,
    request: Request,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    ws = access.check_workspace(svc, principal, workspace_id, "owner")
    svc.repos.workspaces.rename(workspace_id, _clean(body.name))
    audit(svc, request, "workspace.rename", target_type="workspace", target_id=workspace_id, workspace_id=workspace_id)
    return {**svc.repos.workspaces.get(workspace_id), "role": ws["role"]}


@router.delete("/{workspace_id}", responses=S.error_responses(403, 404, 409))
def delete_workspace(
    workspace_id: str,
    request: Request,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    ws = access.check_workspace(svc, principal, workspace_id, "owner")
    if workspace_id == SHARED_WORKSPACE or ws["personal_of"]:
        raise HTTPException(status_code=409, detail="the Shared workspace and personal workspaces cannot be deleted")
    kbs = svc.repos.kbs.count([workspace_id])
    if kbs:
        raise HTTPException(
            status_code=409, detail=f"the workspace still has {kbs} knowledge base(s); delete or move them first"
        )
    svc.repos.workspaces.delete(workspace_id)
    audit(svc, request, "workspace.delete", target_type="workspace", target_id=workspace_id, workspace_id=workspace_id)
    return {"workspace_id": workspace_id, "deleted": True}


@router.put("/{workspace_id}/members", response_model=S.WorkspaceDetail, responses=S.error_responses(403, 404, 409))
def set_member(
    workspace_id: str,
    body: MemberIn,
    request: Request,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    ws = access.check_workspace(svc, principal, workspace_id, "owner")
    if bool(body.email) == bool(body.user_id):
        raise HTTPException(status_code=422, detail="give either email or user_id")
    user = svc.repos.users.by_email(body.email.strip()) if body.email else svc.repos.users.get(body.user_id or "")
    if user is None:
        raise HTTPException(status_code=404, detail="no user with that email; an admin creates accounts")
    if user["disabled_at"]:
        raise HTTPException(status_code=409, detail="this account is disabled")
    current = svc.repos.workspaces.member_role(workspace_id, user["id"])
    if current == "owner" and body.role != "owner" and svc.repos.workspaces.owners(workspace_id) == 1:
        raise HTTPException(
            status_code=409, detail="a workspace needs at least one owner; make someone else owner first"
        )
    if ws["personal_of"] and user["id"] != ws["personal_of"] and body.role == "owner":
        raise HTTPException(
            status_code=409, detail="a personal workspace has one owner; add others as editor or viewer"
        )
    svc.repos.workspaces.set_member(workspace_id, user["id"], body.role)
    audit(
        svc,
        request,
        "workspace.member.set",
        target_type="user",
        target_id=user["id"],
        workspace_id=workspace_id,
        role=body.role,
        previous=current,
    )
    return _detail(svc, {**svc.repos.workspaces.get(workspace_id), "role": ws["role"]})


@router.delete("/{workspace_id}/members/{user_id}", responses=S.error_responses(403, 404, 409))
def remove_member(
    workspace_id: str,
    user_id: str,
    request: Request,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(authenticate),
) -> Dict[str, Any]:
    leaving = user_id == principal.user_id
    access.check_workspace(svc, principal, workspace_id, "viewer" if leaving else "owner")
    role = svc.repos.workspaces.member_role(workspace_id, user_id)
    if role is None:
        raise HTTPException(status_code=404, detail=f"{user_id} is not a member")
    if role == "owner" and svc.repos.workspaces.owners(workspace_id) == 1:
        raise HTTPException(
            status_code=409, detail="a workspace needs at least one owner; make someone else owner first"
        )
    svc.repos.workspaces.remove_member(workspace_id, user_id)
    audit(
        svc,
        request,
        "workspace.member.remove",
        target_type="user",
        target_id=user_id,
        workspace_id=workspace_id,
        previous=role,
    )
    return {"workspace_id": workspace_id, "user_id": user_id, "removed": True}
