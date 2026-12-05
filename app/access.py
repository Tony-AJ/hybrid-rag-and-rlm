"""Who may reach which knowledge base (Stage 13 isolation).

Every knowledge base belongs to one workspace. A caller reaches it through their
role in that workspace:

    viewer   read documents, passages, the map and search; ask questions
    editor   viewer, plus upload, retry, read again, remove documents, and edit
             knowledge base settings
    owner    editor, plus delete knowledge bases, rename the workspace and
             manage its members

An admin (the instance role) reaches everything. A caller with no role in the
workspace gets 404, as if the thing did not exist, so ids reveal nothing. A
caller whose role is too low gets 403. Conversations and feedback stay personal
(app/auth.py `owner_filter`), and a conversation also needs access to its
knowledge base.

A route that names a knowledge base, document, job or conversation must resolve
it through this module.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from app.auth import Principal
from app.storage.db import SHARED_WORKSPACE
from app.storage.repos import WORKSPACE_ROLES

RANK = {role: i for i, role in enumerate(WORKSPACE_ROLES)}
ACTIONS = {"viewer": "read", "editor": "change", "owner": "manage"}


def role_in(principal: Principal, workspace_id: str) -> Optional[str]:
    if principal.is_admin:
        return "owner"
    return principal.roles.get(workspace_id)


def allows(role: Optional[str], need: str) -> bool:
    return role is not None and RANK[role] >= RANK[need]


def workspace_ids(principal: Principal) -> Optional[List[str]]:
    """The workspaces a caller can read; None means all of them (admin)."""
    if principal.is_admin:
        return None
    return [ws for ws, _ in principal.workspaces]


def check_workspace(svc, principal: Principal, workspace_id: str, need: str = "viewer") -> Dict[str, Any]:
    ws = svc.repos.workspaces.get(workspace_id)
    role = role_in(principal, workspace_id) if ws else None
    if ws is None or role is None:
        raise HTTPException(status_code=404, detail=f"no workspace {workspace_id}")
    if not allows(role, need):
        raise HTTPException(
            status_code=403, detail=f"your role in this workspace ({role}) cannot {ACTIONS[need]} it; ask an owner"
        )
    return {**ws, "role": role}


def check_kb(
    svc, principal: Principal, kb: Optional[Dict[str, Any]], kb_id: str, need: str = "viewer"
) -> Dict[str, Any]:
    role = role_in(principal, kb["workspace_id"]) if kb else None
    if kb is None or role is None:
        raise HTTPException(status_code=404, detail=f"no knowledge base {kb_id}")
    if not allows(role, need):
        raise HTTPException(
            status_code=403,
            detail=f"your role in this workspace ({role}) cannot {ACTIONS[need]} this knowledge base; ask an owner",
        )
    return kb


def kb(svc, principal: Principal, kb_id: str, need: str = "viewer") -> Dict[str, Any]:
    return check_kb(svc, principal, svc.repos.kbs.get(kb_id), kb_id, need)


def default_workspace(svc, principal: Principal) -> str:
    """Where a caller's new things go when they do not say: their personal workspace, else Shared."""
    if principal.user_id:
        personal = svc.repos.workspaces.personal(principal.user_id)
        if personal:
            return personal["id"]
        for ws, role in principal.workspaces:
            if allows(role, "editor"):
                return ws
    return SHARED_WORKSPACE


def default_kb(svc, principal: Principal, need: str = "viewer", create: bool = False) -> Dict[str, Any]:
    """The "default" knowledge base of the caller's default workspace (requests that omit kb_id)."""
    workspace_id = default_workspace(svc, principal)
    if create:
        check_workspace(svc, principal, workspace_id, "editor")
        found = svc.kb(None, workspace_id)
    else:
        found = svc.repos.kbs.by_name("default", workspace_id)
        if found is None:
            raise HTTPException(status_code=404, detail="no default knowledge base yet; upload a document first")
    return check_kb(svc, principal, found, found["id"], need)


def document(svc, principal: Principal, doc_id: str, need: str = "viewer") -> Dict[str, Any]:
    doc = svc.repos.documents.get(doc_id)
    found = svc.repos.kbs.get(doc["kb_id"]) if doc else None
    role = role_in(principal, found["workspace_id"]) if found else None
    if doc is None or role is None:
        raise HTTPException(status_code=404, detail=f"no document {doc_id}")
    check_kb(svc, principal, found, found["id"], need)
    return doc


def kb_ids(svc, principal: Principal) -> Optional[List[str]]:
    """Ids of every knowledge base a caller can read; None means all (admin)."""
    scope = workspace_ids(principal)
    return None if scope is None else svc.repos.kbs.ids_in(scope)
