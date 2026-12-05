"""Accounts (Stage 13): passwords, sign-in sessions, lockout and the audit log.

Passwords are hashed with scrypt (hashlib, no extra dependency): N=2^14, r=8,
p=1, a 16-byte random salt and a 32-byte key. The stored form is
`scrypt$16384$8$1$<salt b64>$<hash b64>`, so the cost can rise later without
breaking existing hashes.

A sign-in returns an opaque session token (`hrs_` + 32 random bytes). Only its
SHA-256 is stored. The token expires after `SESSION_TTL_HOURS`, and signing out
or changing the password revokes it.

Lockout: after `LOGIN_MAX_FAILURES` wrong passwords in a row, the account is
locked for `LOGIN_LOCKOUT_MIN` minutes, and even the right password is refused
until then. An unknown email address and a wrong password give the same answer
and take about the same time, so sign-in does not reveal which addresses have
accounts. Sign-in and sign-up are also rate limited per client address
(`RATE_LIMIT_LOGIN_PER_MIN`).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request

from app.config import get_settings
from app.observability import request_id_var

SESSION_PREFIX = "hrs_"
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_LEN = 2**14, 8, 1, 32
MIN_PASSWORD, MAX_PASSWORD = 10, 256
EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,63}$")
# a fixed hash to verify against when the email is unknown, so both paths cost one scrypt
_DUMMY = "scrypt$16384$8$1$AAAAAAAAAAAAAAAAAAAAAA==$" + base64.b64encode(b"\0" * SCRYPT_LEN).decode()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.isoformat(timespec="milliseconds")


# ================================ Passwords ===================================


def password_problem(password: str, email: Optional[str] = None, name: Optional[str] = None) -> Optional[str]:
    """Why a new password is refused, or None. Length matters most; no composition rules (NIST SP 800-63B)."""
    if len(password) < MIN_PASSWORD:
        return f"a password needs at least {MIN_PASSWORD} characters"
    if len(password) > MAX_PASSWORD:
        return f"a password can have at most {MAX_PASSWORD} characters"
    if len(set(password)) < 4:
        return "a password needs more than a few different characters"
    lowered = password.lower()
    for part in filter(None, ((email or "").split("@")[0].lower(), (name or "").lower())):
        if len(part) >= 4 and part in lowered:
            return "a password must not contain your name or email address"
    return None


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=SCRYPT_LEN, maxmem=64 * 2**20
    )
    return (
        f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"
    )


def verify_password(password: str, stored: Optional[str]) -> bool:
    try:
        scheme, n, r, p, salt, expected = (stored or _DUMMY).split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=base64.b64decode(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=SCRYPT_LEN,
            maxmem=64 * 2**20,
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, base64.b64decode(expected)) and stored is not None


def valid_email(email: str) -> str:
    email = email.strip().lower()
    if not EMAIL.match(email):
        raise HTTPException(status_code=422, detail="enter an email address like name@example.com")
    return email


# ================================ Sessions ====================================


def new_session_token() -> str:
    return SESSION_PREFIX + secrets.token_urlsafe(32)


def start_session(svc, user: Dict[str, Any], client: Optional[str] = None) -> Dict[str, Any]:
    token = new_session_token()
    expires = stamp(utcnow() + timedelta(hours=get_settings().session_ttl_hours))
    session = svc.repos.sessions.create(user["id"], token, expires, client)
    return {"token": token, "expires_at": expires, "session_id": session["id"]}


def session_is_live(session: Optional[Dict[str, Any]]) -> bool:
    if session is None or session["revoked_at"]:
        return False
    try:
        return datetime.fromisoformat(session["expires_at"]) > utcnow()
    except ValueError:
        return False


# ================================ Sign-in =====================================


class LoginRefused(HTTPException):
    pass


def check_login(svc, email: str, password: str) -> Dict[str, Any]:
    """The user for a correct email and password, or an HTTP error. Counts failures and locks."""
    settings = get_settings()
    row = svc.repos.users.credentials(email.strip().lower()) if email else None
    now = utcnow()
    if row and row["locked_until"]:
        try:
            until = datetime.fromisoformat(row["locked_until"])
        except ValueError:
            until = now
        if until > now:
            verify_password(password, None)  # same cost as a real check
            minutes = max(1, int((until - now).total_seconds() // 60) + 1)
            raise LoginRefused(
                status_code=429,
                detail=f"too many failed sign-ins; try again in {minutes} min",
                headers={"Retry-After": str(int((until - now).total_seconds()) + 1)},
            )
    ok = verify_password(password, row["password_hash"] if row else None)
    if not row or not ok:
        if row:
            failures = row["failed_logins"] + 1
            lock = None
            if failures >= settings.login_max_failures:
                lock = stamp(now + timedelta(minutes=settings.login_lockout_min))
            svc.repos.users.login_failed(row["id"], lock)
        raise LoginRefused(status_code=401, detail="wrong email or password")
    if row["disabled_at"]:
        raise LoginRefused(status_code=403, detail="this account is disabled; ask an admin")
    svc.repos.users.login_succeeded(row["id"])
    return svc.repos.users.get(row["id"])


def client_ip(request: Optional[Request]) -> Optional[str]:
    if request is None or request.client is None:
        return None
    return request.client.host


# ================================ Audit =======================================


def audit(
    svc,
    request: Optional[Request],
    action: str,
    outcome: str = "ok",
    principal=None,
    target_type: Optional[str] = None,
    target_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    **details: Any,
) -> None:
    """Record a security event. Ids and decisions only: never passwords, tokens, questions or document text.

    An audit failure is logged and never fails the request.
    """
    if principal is None and request is not None:
        principal = getattr(request.state, "principal", None)
    try:
        svc.repos.audit.log(
            action,
            outcome,
            actor_id=getattr(principal, "id", None),
            actor_kind=getattr(principal, "kind", None),
            target_type=target_type,
            target_id=target_id,
            workspace_id=workspace_id,
            ip=client_ip(request),
            request_id=None if request_id_var.get() == "-" else request_id_var.get(),
            details=details,
        )
    except Exception:  # noqa: BLE001 - the audit log must not break the request it records
        import logging

        logging.getLogger("app.audit").exception("audit event not stored", extra={"action": action})
