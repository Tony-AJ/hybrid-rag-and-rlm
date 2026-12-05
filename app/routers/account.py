"""Sign-up, sign-in, sign-out, password change and the caller's own API keys (Stage 13).

    GET  /auth/options       what the sign-in page needs before anyone signs in (open)
    POST /auth/register      create an account (when ALLOW_SIGNUP=true), signed in at once
    POST /auth/login         email and password; returns a session token, shown once
    POST /auth/logout        end the current session
    POST /auth/password      change the password; every other session ends
    GET  /auth/api-keys      the caller's own keys
    POST /auth/api-keys      a new key for the caller, shown once
    DELETE /auth/api-keys/{id}

A new account gets a personal workspace. `/auth/register` and `/auth/login` take
no credential and are rate limited per client address. Every outcome, including
refusals, goes to the audit log, without passwords or tokens.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from app import schemas as S
from app.accounts import (
    MAX_PASSWORD,
    MIN_PASSWORD,
    LoginRefused,
    audit,
    check_login,
    client_ip,
    hash_password,
    password_problem,
    start_session,
    valid_email,
)
from app.auth import LIMITER, Principal, new_key, require_user
from app.config import get_settings
from app.dependencies import get_ingestion
from app.ingestion.service import IngestionService

public = APIRouter(prefix="/auth", tags=["account"])
router = APIRouter(prefix="/auth", tags=["account"])


class RegisterIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=320)
    name: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=MAX_PASSWORD)


class LoginIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=1, max_length=320)
    password: str = Field(min_length=1, max_length=MAX_PASSWORD)


class PasswordIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(min_length=1, max_length=MAX_PASSWORD)
    new_password: str = Field(min_length=1, max_length=MAX_PASSWORD)


class OwnKeyIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)


def _throttle(request: Request) -> None:
    LIMITER.hit("login", f"ip:{client_ip(request) or 'unknown'}", get_settings().rate_limit_login_per_min)


def create_account(svc: IngestionService, email: str, name: str, password: str, role: str = "user") -> Dict[str, Any]:
    """A user with a personal workspace. Raises 409 for a taken email, 422 for a weak password."""
    email = valid_email(email)
    name = " ".join(name.split())
    if not name:
        raise HTTPException(status_code=422, detail="enter a name")
    problem = password_problem(password, email, name)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    if svc.repos.users.by_email(email):
        raise HTTPException(status_code=409, detail="an account with this email already exists")
    user = svc.repos.users.create(name, role, email, hash_password(password))
    svc.repos.workspaces.create(f"{name}'s workspace", user["id"], personal=True)
    return user


@public.get("/options")
def options() -> Dict[str, Any]:
    """Whether credentials are checked, sign-up is open, and the password rule (no credential needed)."""
    settings = get_settings()
    return {
        "auth_enabled": settings.auth_enabled,
        "signup": settings.allow_signup,
        "password_min": MIN_PASSWORD,
        "password_max": MAX_PASSWORD,
    }


@public.post("/register", status_code=201, response_model=S.SessionOut, responses=S.error_responses(403, 409, 429))
def register(body: RegisterIn, request: Request, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    _throttle(request)
    if not get_settings().allow_signup:
        audit(svc, request, "auth.register", "denied", reason="signup_closed")
        raise HTTPException(status_code=403, detail="sign-up is closed on this server; ask an admin for an account")
    try:
        user = create_account(svc, body.email, body.name, body.password)
    except HTTPException as exc:
        audit(svc, request, "auth.register", "denied", reason=str(exc.detail))
        raise
    session = start_session(svc, user, request.headers.get("user-agent"))
    audit(svc, request, "auth.register", "ok", principal=_actor(user), target_type="user", target_id=user["id"])
    return {"token": session["token"], "expires_at": session["expires_at"], "user": user}


@public.post("/login", response_model=S.SessionOut, responses=S.error_responses(403, 429))
def login(body: LoginIn, request: Request, svc: IngestionService = Depends(get_ingestion)) -> Dict[str, Any]:
    _throttle(request)
    try:
        user = check_login(svc, body.email, body.password)
    except LoginRefused as exc:
        found = svc.repos.users.by_email(body.email.strip()) if body.email.strip() else None
        audit(
            svc,
            request,
            "auth.login",
            "locked" if exc.status_code == 429 else "denied",
            target_type="user",
            target_id=found["id"] if found else None,
            reason=str(exc.detail),
        )
        raise
    session = start_session(svc, user, request.headers.get("user-agent"))
    audit(
        svc, request, "auth.login", "ok", principal=_actor(user), target_type="session", target_id=session["session_id"]
    )
    return {"token": session["token"], "expires_at": session["expires_at"], "user": user}


def _actor(user: Dict[str, Any]) -> Principal:
    return Principal(user["id"], user["name"], user["role"], "session", user["id"], user["email"])


@router.post("/logout")
def logout(
    request: Request, svc: IngestionService = Depends(get_ingestion), principal: Principal = Depends(require_user)
):
    if principal.kind != "session":
        raise HTTPException(status_code=400, detail="signing out ends a session; to stop an API key, revoke it")
    svc.repos.sessions.revoke(principal.credential_id)
    audit(svc, request, "auth.logout", "ok", target_type="session", target_id=principal.credential_id)
    return {"signed_out": True}


@router.post("/password", responses=S.error_responses(403, 422))
def change_password(
    body: PasswordIn,
    request: Request,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(require_user),
) -> Dict[str, Any]:
    _throttle(request)
    try:
        check_login(svc, principal.email or "", body.current_password)
    except LoginRefused as exc:
        audit(svc, request, "auth.password", "denied", target_type="user", target_id=principal.user_id)
        if exc.status_code == 401:
            raise HTTPException(status_code=403, detail="the current password is wrong") from exc
        raise
    problem = password_problem(body.new_password, principal.email, principal.name)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    svc.repos.users.update(principal.user_id, password_hash=hash_password(body.new_password))
    ended = svc.repos.sessions.revoke_for_user(principal.user_id)
    audit(svc, request, "auth.password", "ok", target_type="user", target_id=principal.user_id, sessions_ended=ended)
    out: Dict[str, Any] = {"changed": True, "sessions_ended": ended}
    if principal.kind == "session":  # keep the caller signed in on this device
        out.update(start_session(svc, svc.repos.users.get(principal.user_id), request.headers.get("user-agent")))
        out.pop("session_id", None)
    return out


@router.get("/api-keys", response_model=S.ApiKeyList)
def own_keys(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(require_user),
) -> Dict[str, Any]:
    page = svc.repos.api_keys.list(limit, offset, user_id=principal.user_id)
    return {"total": page["total"], "limit": limit, "offset": offset, "api_keys": page["items"]}


@router.post("/api-keys", status_code=201, response_model=S.ApiKeyCreated)
def create_own_key(
    body: OwnKeyIn,
    request: Request,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(require_user),
) -> Dict[str, Any]:
    key = new_key()
    user = svc.repos.users.get(principal.user_id)
    row = svc.repos.api_keys.create(body.name.strip(), user["role"], key, user_id=principal.user_id)
    audit(svc, request, "key.create", "ok", target_type="api_key", target_id=row["id"], role=row["role"])
    return {**row, "key": key, "note": "store this key now; it is not shown again"}


@router.delete("/api-keys/{key_id}", response_model=S.ApiKeyOut, responses=S.error_responses(404))
def revoke_own_key(
    key_id: str,
    request: Request,
    svc: IngestionService = Depends(get_ingestion),
    principal: Principal = Depends(require_user),
) -> Dict[str, Any]:
    row = svc.repos.api_keys.get(key_id)
    if row is None or row["user_id"] != principal.user_id:
        raise HTTPException(status_code=404, detail=f"no API key {key_id}")
    audit(svc, request, "key.revoke", "ok", target_type="api_key", target_id=key_id)
    return svc.repos.api_keys.revoke(key_id)
