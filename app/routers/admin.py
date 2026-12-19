"""Administration (Stage 11). Admin only.

Feedback review: `GET /admin/feedback` lists ratings and "unsupported answer"
reports with the question, answer, citations and trace id, plus totals;
`PATCH /admin/feedback/{id}` marks a report reviewed or dismissed with a note.

API keys:

`POST /admin/api-keys` returns the new key once; only its SHA-256 is stored.
A key belongs to a user (`user_id`); without one, a user of the key's name is
created and made an editor of the Shared workspace, as keys behaved before
Stage 13. `GET /admin/api-keys` lists keys without secrets.
`DELETE /admin/api-keys/{id}` revokes a key; it is refused from the next request on.

Users (Stage 13):

`POST /admin/users` creates an account with a personal workspace; without a
password, a random one is returned once. `PATCH /admin/users/{id}` renames,
changes the role, resets the password or disables the account (which ends its
sessions and revokes its keys). The last admin cannot be demoted or disabled.
`DELETE /admin/users/{id}` erases an account and what is theirs (app/retention.py).

Retention (Stage 13): `GET /admin/retention` shows the settings and what a purge
would remove; `POST /admin/retention/purge` removes it.

Operations (Stage 16): `GET /admin/metrics` (JSON, or `?format=prometheus`) reports requests,
latency, model calls and errors, ingestion jobs, storage, disk, process and backup age
(app/metrics.py). `POST /admin/backups` takes a consistent backup while the server runs
and prunes beyond BACKUP_KEEP; `GET /admin/backups` lists them.

Audit log (Stage 13): `GET /admin/audit` lists security events, newest first:
sign-ins and their failures, sign-ups, sign-outs, password changes, user and key
changes, workspace and membership changes, knowledge base and document creation
and deletion, feedback reviews, and every 401 or 403 on the API. Events carry
ids, outcomes, the client address and the request id, never passwords, tokens,
questions or document text.
"""

from __future__ import annotations

import secrets
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from app import backup, metrics, retention
from app import schemas as S
from app.accounts import MAX_PASSWORD, audit, hash_password, password_problem, stamp, utcnow
from app.auth import Principal, new_key, require_admin
from app.config import get_settings
from app.dependencies import get_ingestion
from app.ingestion.service import IngestionService
from app.routers.account import create_account
from app.storage.db import SHARED_WORKSPACE

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])


class ApiKeyIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    role: Literal["admin", "user"] = "user"
    user_id: Optional[str] = Field(default=None, max_length=64, description="the key's user; omitted: a new user")


@router.post("/api-keys", status_code=201, response_model=S.ApiKeyCreated, responses=S.error_responses(404, 409))
def create_key(body: ApiKeyIn, request: Request, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    name = body.name.strip()
    if body.user_id:
        user = svc.repos.users.get(body.user_id)
        if user is None:
            raise HTTPException(status_code=404, detail=f"no user {body.user_id}")
        if user["disabled_at"]:
            raise HTTPException(status_code=409, detail="this account is disabled")
        if body.role == "admin" and user["role"] != "admin":
            raise HTTPException(status_code=409, detail="an admin key needs an admin user")
    else:  # a service user, editor of Shared: how keys worked before accounts existed
        user = svc.repos.users.create(name, body.role)
        svc.repos.workspaces.set_member(SHARED_WORKSPACE, user["id"], "owner" if body.role == "admin" else "editor")
    key = new_key()
    row = svc.repos.api_keys.create(name, body.role, key, user_id=user["id"])
    audit(svc, request, "key.create", target_type="api_key", target_id=row["id"], user_id=user["id"], role=body.role)
    return {**row, "key": key, "note": "store this key now; it is not shown again"}


@router.get("/api-keys", response_model=S.ApiKeyList)
def list_keys(
    limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), svc: IngestionService = Depends(get_ingestion)
) -> Dict[str, Any]:
    page = svc.repos.api_keys.list(limit, offset)
    return {"total": page["total"], "limit": limit, "offset": offset, "api_keys": page["items"]}


@router.delete("/api-keys/{key_id}", response_model=S.ApiKeyOut, responses=S.error_responses(404))
def revoke_key(key_id: str, request: Request, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    if svc.repos.api_keys.get(key_id) is None:
        raise HTTPException(status_code=404, detail=f"no API key {key_id}")
    audit(svc, request, "key.revoke", target_type="api_key", target_id=key_id)
    return svc.repos.api_keys.revoke(key_id)


# ------------------------------------------------------------------ users


class UserIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    name: str = Field(min_length=1, max_length=100)
    role: Literal["admin", "user"] = "user"
    password: Optional[str] = Field(default=None, max_length=MAX_PASSWORD, description="omitted: a random one")


class UserPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    role: Optional[Literal["admin", "user"]] = None
    disabled: Optional[bool] = None
    password: Optional[str] = Field(default=None, max_length=MAX_PASSWORD, description="set a new password")


@router.get("/users", response_model=S.UserList)
def list_users(
    limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), svc: IngestionService = Depends(get_ingestion)
) -> Dict[str, Any]:
    page = svc.repos.users.list(limit, offset)
    return {"total": page["total"], "limit": limit, "offset": offset, "users": page["items"]}


@router.post("/users", status_code=201, response_model=S.UserCreated, responses=S.error_responses(409))
def create_user(body: UserIn, request: Request, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    generated = body.password is None
    password = body.password if body.password is not None else secrets.token_urlsafe(12)
    user = create_account(svc, body.email, body.name, password, body.role)
    audit(svc, request, "user.create", target_type="user", target_id=user["id"], role=body.role)
    return {**user, "password": password if generated else None}


@router.patch("/users/{user_id}", response_model=S.UserOut, responses=S.error_responses(404, 409, 422))
def update_user(
    user_id: str, body: UserPatch, request: Request, svc: IngestionService = Depends(get_ingestion)
) -> Dict[str, Any]:
    user = svc.repos.users.get(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"no user {user_id}")
    last_admin = user["role"] == "admin" and not user["disabled_at"] and svc.repos.users.admins() == 1
    if last_admin and (body.role == "user" or body.disabled):
        raise HTTPException(status_code=409, detail="this is the last admin; make another admin first")
    fields: Dict[str, Any] = {}
    if body.name is not None:
        fields["name"] = " ".join(body.name.split()) or user["name"]
    if body.role is not None:
        fields["role"] = body.role
    if body.password is not None:
        problem = password_problem(body.password, user["email"], user["name"])
        if problem:
            raise HTTPException(status_code=422, detail=problem)
        fields.update(password_hash=hash_password(body.password), failed_logins=0, locked_until=None)
    if body.disabled is not None:
        fields["disabled_at"] = stamp(utcnow()) if body.disabled else None
    updated = svc.repos.users.update(user_id, **fields) if fields else user
    ended = revoked = 0
    if body.disabled or body.password is not None:
        ended = svc.repos.sessions.revoke_for_user(user_id)
    if body.disabled:
        revoked = svc.repos.api_keys.revoke_for_user(user_id)
    changes = sorted(k for k in fields if k not in ("password_hash", "failed_logins", "locked_until"))
    if body.password is not None:
        changes.append("password")
    audit(
        svc,
        request,
        "user.update",
        target_type="user",
        target_id=user_id,
        changes=changes,
        sessions_ended=ended,
        keys_revoked=revoked,
    )
    return updated


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["open", "reviewed", "dismissed"]
    note: str = Field(default="", max_length=2000)


@router.get("/feedback", response_model=S.FeedbackQueue)
def feedback_queue(
    kind: Optional[Literal["rating", "unsupported"]] = None,
    status: Optional[Literal["open", "reviewed", "dismissed", "recorded"]] = None,
    kb_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
) -> Dict[str, Any]:
    page = svc.repos.feedback.queue(kind, status, kb_id, limit, offset)
    return {
        "total": page["total"],
        "limit": limit,
        "offset": offset,
        "summary": svc.repos.feedback.summary(),
        "feedback": page["items"],
    }


@router.patch("/feedback/{feedback_id}", response_model=S.FeedbackOut, responses=S.error_responses(404, 409))
def review_feedback(
    feedback_id: str,
    body: ReviewIn,
    request: Request,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(require_admin),
) -> Dict[str, Any]:
    item = svc.repos.feedback.get(feedback_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"no feedback {feedback_id}")
    if item["kind"] != "unsupported":
        raise HTTPException(status_code=409, detail="only unsupported-answer reports are reviewed")
    out = svc.repos.feedback.review(feedback_id, body.status, body.note.strip(), principal.id)
    audit(svc, request, "feedback.review", target_type="feedback", target_id=feedback_id, status=body.status)
    return out


# ------------------------------------------------------------------ audit log


@router.get("/audit", response_model=S.AuditList)
def audit_log(
    action: Optional[str] = Query(None, max_length=60, description="an action, or a prefix such as auth"),
    actor_id: Optional[str] = Query(None, max_length=64),
    outcome: Optional[Literal["ok", "denied", "locked"]] = None,
    since: Optional[str] = Query(None, max_length=40, description="ISO time"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
) -> Dict[str, Any]:
    page = svc.repos.audit.list(action, actor_id, outcome, since, limit, offset)
    return {"total": page["total"], "limit": limit, "offset": offset, "events": page["items"]}


@router.delete("/users/{user_id}", responses=S.error_responses(404, 409))
def erase_user(
    user_id: str,
    request: Request,
    delete_data: bool = Query(False, description="also delete their personal workspace's knowledge bases"),
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(require_admin),
) -> Dict[str, Any]:
    user = svc.repos.users.get(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"no user {user_id}")
    if user_id == principal.user_id:
        raise HTTPException(status_code=409, detail="you cannot erase your own account; ask another admin")
    if user["role"] == "admin" and not user["disabled_at"] and svc.repos.users.admins() == 1:
        raise HTTPException(status_code=409, detail="this is the last admin; make another admin first")
    try:
        out = retention.erase_user(svc, user_id, delete_data)
    except retention.EraseRefused as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    audit(
        svc,
        request,
        "user.erase",
        target_type="user",
        target_id=user_id,
        **{k: v for k, v in out.items() if k != "user_id"},
    )
    return out


# ------------------------------------------------------------------ retention


class PurgeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dry_run: bool = False


@router.get("/retention")
def retention_status(svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    settings = get_settings()
    preview = retention.purge(svc.repos, settings.retention_days, settings.audit_retention_days, dry_run=True)
    return {
        "retention_days": settings.retention_days,
        "audit_retention_days": settings.audit_retention_days,
        "log_content": settings.log_content,
        "would_remove": preview["would_remove"],
        "cutoffs": preview["cutoffs"],
    }


@router.post("/retention/purge")
def retention_purge(body: PurgeIn, request: Request, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    settings = get_settings()
    out = retention.purge(svc.repos, settings.retention_days, settings.audit_retention_days, dry_run=body.dry_run)
    if not body.dry_run:
        audit(svc, request, "retention.purge", **out["removed"])
    return out


# ------------------------------------------------------------ operations (Stage 16)


@router.get("/metrics")
def operational_metrics(
    format: Literal["json", "prometheus"] = "json", svc: IngestionService = Depends(get_ingestion)
) -> Any:
    snap = metrics.snapshot(svc, get_settings())
    if format == "prometheus":
        return PlainTextResponse(metrics.prometheus(snap), media_type="text/plain; version=0.0.4")
    return snap


class BackupIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Optional[str] = Field(default=None, max_length=40, pattern=r"^[A-Za-z0-9_-]+$")


@router.get("/backups")
def list_backups() -> Dict[str, Any]:
    settings = get_settings()
    rows = backup.list_backups(settings.backup_dir)
    return {"backups": rows, "keep": settings.backup_keep, "interval_hours": settings.backup_interval_hours}


@router.post("/backups", status_code=201, responses=S.error_responses(409))
def take_backup(body: BackupIn, request: Request, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    try:
        out = backup.take(svc, get_settings(), body.label)
    except backup.BackupError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    audit(svc, request, "backup.create", target_type="backup", target_id=out["name"], pruned=len(out["pruned"]))
    return out
