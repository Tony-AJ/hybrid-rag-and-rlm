"""Authentication, roles and rate limits for the product API (Stages 11 and 13).

Callers present a credential as `Authorization: Bearer <token>` or `X-API-Key: <token>`:

- a sign-in session token (`hrs_...`, from `POST /v1/auth/login`; app/accounts.py), or
- an API key (`hrr_...`), which belongs to a user.

- The bootstrap admin key is `ADMIN_API_KEY` (environment or `.env`). It is never
  stored; it is used to create the other keys.
- Keys created with `POST /v1/admin/api-keys` are shown once. Only their SHA-256
  is stored. A revoked key is refused at once.
- Roles: `admin` (everything, including users, keys, the audit log, feedback
  review, traces and model usage) and `user` (the knowledge bases of their
  workspaces, as their workspace role allows, and their own conversations and
  feedback). A key's role never exceeds its user's role.
- A disabled user is refused at once, whatever the credential.
- `AUTH_ENABLED=false` (the dev and test default; prod refuses it) makes every
  caller the local `anonymous` admin.

Rate limits are per caller (key id, or client address when anonymous), over a
sliding minute: `RATE_LIMIT_PER_MIN` for every product request and
`RATE_LIMIT_MODEL_PER_MIN` for the requests that call the model. Over the limit:
429 with `Retry-After`. The limiter is in memory, per process; Stage 16 moves it
to a shared store for multi-instance deployments.

Workspace roles (viewer, editor, owner) and the isolation checks are in app/access.py.
"""

from __future__ import annotations

import hmac
import math
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Deque, Dict, Optional, Tuple

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.accounts import SESSION_PREFIX, session_is_live
from app.config import get_settings
from app.dependencies import get_ingestion

ROLES = ("admin", "user")
KEY_PREFIX = "hrr_"
TOUCH_EVERY_S = 60.0


@dataclass(frozen=True)
class Principal:
    id: str  # the user id for people; "anonymous" or "bootstrap-admin" otherwise
    name: str
    role: str
    kind: str  # anonymous | bootstrap | api_key | session
    user_id: Optional[str] = None
    email: Optional[str] = None
    credential_id: Optional[str] = None  # the key or session id
    workspaces: Tuple[Tuple[str, str], ...] = field(default=())  # (workspace id, role)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def roles(self) -> Dict[str, str]:
        return dict(self.workspaces)


ANONYMOUS = Principal("anonymous", "anonymous", "admin", "anonymous")
BOOTSTRAP = Principal("bootstrap-admin", "bootstrap admin (ADMIN_API_KEY)", "admin", "bootstrap")


def new_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


@lru_cache(maxsize=1)
def bootstrap_key() -> Optional[str]:
    """ADMIN_API_KEY, read once (restart to change it). Shorter than 16 characters: ignored."""
    from app.llm.providers import resolve_key

    key = resolve_key("ADMIN_API_KEY")
    return key if key and len(key) >= 16 else None


def presented_key(request: Request) -> Optional[str]:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return request.headers.get("x-api-key", "").strip() or None


# ================================ Rate limits =================================


class RateLimiter:
    """Sliding one-minute window per (bucket, caller). Bounded memory: least recently used callers drop."""

    def __init__(self, window_s: float = 60.0, max_callers: int = 10_000, clock=time.monotonic):
        self.window_s, self.max_callers, self.clock = window_s, max_callers, clock
        self._hits: "OrderedDict[Tuple[str, str], Deque[float]]" = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, bucket: str, caller: str, limit: int) -> None:
        if limit <= 0:
            return
        now = self.clock()
        key = (bucket, caller)
        with self._lock:
            hits = self._hits.pop(key, None) or deque()
            while hits and hits[0] <= now - self.window_s:
                hits.popleft()
            if len(hits) >= limit:
                self._hits[key] = hits
                retry = max(1, math.ceil(hits[0] + self.window_s - now))
                raise HTTPException(
                    status_code=429,
                    detail=f"rate limit: {limit} {'model ' if bucket == 'model' else ''}requests per minute",
                    headers={"Retry-After": str(retry), "X-RateLimit-Limit": str(limit), "X-RateLimit-Remaining": "0"},
                )
            hits.append(now)
            self._hits[key] = hits
            while len(self._hits) > self.max_callers:
                self._hits.popitem(last=False)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


LIMITER = RateLimiter()


def _caller(request: Request, principal: Principal) -> str:
    if principal.kind != "anonymous":
        return principal.id
    return f"ip:{request.client.host if request.client else 'unknown'}"


# ================================ Dependencies ================================


BEARER = HTTPBearer(auto_error=False, description="API key as a bearer token")
HEADER = APIKeyHeader(name="X-API-Key", auto_error=False, description="API key header")


def authenticate(
    request: Request,
    svc=Depends(get_ingestion),
    _bearer: Optional[HTTPAuthorizationCredentials] = Security(BEARER),
    _header: Optional[str] = Security(HEADER),
) -> Principal:
    """The caller, and the general rate limit. Every product route depends on it.

    The two security parameters only declare the schemes in OpenAPI; the key is read from the request.
    """
    settings = get_settings()
    if not settings.auth_enabled:
        principal = ANONYMOUS
    else:
        key = presented_key(request)
        if not key:
            raise HTTPException(
                status_code=401, detail="an API key is required", headers={"WWW-Authenticate": "Bearer"}
            )
        boot = bootstrap_key()
        if boot and hmac.compare_digest(key.encode("utf-8"), boot.encode("utf-8")):
            principal = BOOTSTRAP
        elif key.startswith(SESSION_PREFIX):
            principal = _from_session(svc, key)
        else:
            principal = _from_key(svc, key)
    request.state.principal = principal
    LIMITER.hit("all", _caller(request, principal), settings.rate_limit_per_min)
    return principal


def _refuse(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def _person(svc, user: Dict, role: str, kind: str, credential_id: str) -> Principal:
    if user["disabled_at"]:
        raise _refuse("this account is disabled")
    workspaces = tuple(sorted(svc.repos.workspaces.roles(user["id"]).items()))
    return Principal(user["id"], user["name"], role, kind, user["id"], user["email"], credential_id, workspaces)


def _from_key(svc, key: str) -> Principal:
    row = svc.repos.api_keys.by_key(key)
    if row is None or row["revoked_at"]:
        raise _refuse("invalid or revoked API key")
    user = svc.repos.users.get(row["user_id"]) if row.get("user_id") else None
    if user is None:
        raise _refuse("this API key has no user; ask an admin for a new key")
    _touch(row, svc.repos.api_keys.touch)
    role = "admin" if row["role"] == "admin" and user["role"] == "admin" else "user"
    return _person(svc, user, role, "api_key", row["id"])


def _from_session(svc, token: str) -> Principal:
    session = svc.repos.sessions.by_token(token)
    if not session_is_live(session):
        raise _refuse("the session has ended; sign in again")
    user = svc.repos.users.get(session["user_id"])
    if user is None:
        raise _refuse("the session has ended; sign in again")
    _touch(session, svc.repos.sessions.touch)
    return _person(svc, user, user["role"], "session", session["id"])


def _touch(row, touch) -> None:
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc)
    last = row.get("last_used_at")
    if last:
        try:
            if (stamp - datetime.fromisoformat(last)).total_seconds() < TOUCH_EVERY_S:
                return
        except ValueError:
            pass
    touch(row["id"], stamp.isoformat(timespec="milliseconds"))


def require_admin(principal: Principal = Depends(authenticate)) -> Principal:
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="this endpoint needs the admin role")
    return principal


def limit_model_calls(request: Request, principal: Principal = Depends(authenticate)) -> Principal:
    """The lower per-minute limit for requests that call the model."""
    LIMITER.hit("model", _caller(request, principal), get_settings().rate_limit_model_per_min)
    return principal


def require_user(principal: Principal = Depends(authenticate)) -> Principal:
    """Routes about "my account" need a person, not the anonymous or bootstrap admin."""
    if principal.user_id is None:
        raise HTTPException(status_code=400, detail="sign in as a user for this; the bootstrap admin has no account")
    return principal


def owner_filter(principal: Principal) -> Optional[str]:
    """Whose conversations and feedback a caller sees: an admin sees all (None), a user their own."""
    return None if principal.is_admin else principal.id
