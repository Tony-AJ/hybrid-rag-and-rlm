"""Stage 13 step 2: accounts, sign-in sessions, lockout, own keys, workspaces and members."""

import dataclasses
import json
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app import accounts, auth
from app.config import get_settings
from app.llm.providers import MockProvider
from app.storage.db import SHARED_WORKSPACE
from tests.test_checks_kb import kb  # noqa: F401  (fixture)

BOOT = "boot-admin-key-0123456789"
PASSWORD = "correct horse battery"


@pytest.fixture
def api(kb, monkeypatch):  # noqa: F811
    from app import dependencies
    from app.main import app
    from app.routers import account as account_router
    from app.routers import me as me_router

    svc, kb_id, _ = kb
    state = {
        "settings": dataclasses.replace(
            get_settings(), auth_enabled=True, rate_limit_per_min=0, rate_limit_model_per_min=0
        )
    }
    for module in (auth, dependencies, me_router, accounts, account_router):
        monkeypatch.setattr(module, "get_settings", lambda: state["settings"])
    monkeypatch.setattr(auth, "bootstrap_key", lambda: BOOT)
    auth.LIMITER.reset()
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    app.dependency_overrides[dependencies.get_llm] = lambda: MockProvider(script=["ANSWER: no."])
    yield TestClient(app), svc, kb_id, state
    auth.LIMITER.reset()
    app.dependency_overrides.pop(dependencies.get_ingestion, None)
    app.dependency_overrides.pop(dependencies.get_llm, None)


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def make_user(http, email, name, role="user", password=PASSWORD):
    res = http.post(
        "/v1/admin/users", json={"email": email, "name": name, "role": role, "password": password}, headers=bearer(BOOT)
    )
    assert res.status_code == 201, res.text
    return res.json()


def login(http, email, password=PASSWORD):
    return http.post("/v1/auth/login", json={"email": email, "password": password})


def token(http, email, password=PASSWORD):
    res = login(http, email, password)
    assert res.status_code == 200, res.text
    return res.json()["token"]


# ------------------------------------------------------------------ passwords


def test_password_hashing():
    stored = accounts.hash_password(PASSWORD)
    assert stored.startswith("scrypt$16384$8$1$") and PASSWORD not in stored
    assert accounts.verify_password(PASSWORD, stored)
    assert not accounts.verify_password(PASSWORD + "x", stored)
    assert accounts.hash_password(PASSWORD) != stored  # salted
    assert not accounts.verify_password(PASSWORD, None)
    assert not accounts.verify_password(PASSWORD, "plain")
    assert not accounts.verify_password(PASSWORD, "md5$1$2$3$4$5")


def test_password_policy():
    assert accounts.password_problem("short") and accounts.password_problem("a" * 300)
    assert accounts.password_problem("aaaaaaaaaaaa")  # too few different characters
    assert accounts.password_problem("ana.lopez-2026!", "ana.lopez@example.com")
    assert accounts.password_problem("my name is Brendan", None, "Brendan")
    assert accounts.password_problem(PASSWORD, "ana@example.com", "Ana") is None


# ------------------------------------------------------------------ sign-in


def test_admin_creates_user_who_signs_in(api):
    http, svc, _, _ = api
    created = http.post("/v1/admin/users", json={"email": "Ana@Example.com", "name": "Ana"}, headers=bearer(BOOT))
    assert created.status_code == 201
    user = created.json()
    assert user["email"] == "ana@example.com" and user["role"] == "user" and len(user["password"]) >= 12
    assert "password_hash" not in user
    assert http.get("/v1/admin/users", headers=bearer(BOOT)).json()["users"][0].get("password") is None

    res = login(http, "ANA@example.com", user["password"])
    assert res.status_code == 200
    body = res.json()
    assert body["token"].startswith("hrs_") and body["user"]["id"] == user["id"] and body["expires_at"]
    stored = svc.repos.db.one("SELECT token_hash FROM sessions")["token_hash"]
    assert body["token"] not in stored

    me = http.get("/v1/me", headers=bearer(body["token"])).json()
    assert me["kind"] == "session" and me["id"] == user["id"] and me["user"]["email"] == "ana@example.com"
    assert [w["name"] for w in me["workspaces"]] == ["Ana's workspace"]
    assert me["workspaces"][0]["role"] == "owner" and me["default_workspace"] == me["workspaces"][0]["id"]
    assert me["server"]["signup"] is False
    assert (
        http.post("/v1/admin/users", json={"email": "ana@example.com", "name": "A"}, headers=bearer(BOOT)).status_code
        == 409
    )


def test_wrong_password_and_unknown_email_look_the_same(api):
    http, svc, _, _ = api
    make_user(http, "ana@example.com", "Ana")
    wrong = login(http, "ana@example.com", "not the password")
    unknown = login(http, "nobody@example.com", "not the password")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["error"]["message"] == unknown.json()["error"]["message"] == "wrong email or password"
    events = svc.repos.audit.list(action="auth.login")["items"]
    assert [e["outcome"] for e in events] == ["denied", "denied"]
    assert "not the password" not in json.dumps(events)


def test_lockout_after_repeated_failures(api):
    http, svc, _, state = api
    state["settings"] = dataclasses.replace(state["settings"], login_max_failures=3, login_lockout_min=15)
    user = make_user(http, "ana@example.com", "Ana")
    assert [login(http, "ana@example.com", "wrong password!").status_code for _ in range(3)] == [401, 401, 401]
    locked = login(http, "ana@example.com")  # even the right password
    assert locked.status_code == 429 and int(locked.headers["Retry-After"]) > 60
    assert "try again in" in locked.json()["error"]["message"]
    assert svc.repos.audit.list(outcome="locked")["total"] == 1
    # an admin's password reset unlocks
    reset = http.patch(f"/v1/admin/users/{user['id']}", json={"password": "a brand new secret"}, headers=bearer(BOOT))
    assert reset.status_code == 200
    assert login(http, "ana@example.com", "a brand new secret").status_code == 200
    # the lock ends by itself too
    for _ in range(3):
        login(http, "ana@example.com", "wrong password!")
    past = accounts.stamp(accounts.utcnow() - timedelta(minutes=1))
    svc.repos.db.execute("UPDATE users SET locked_until = ? WHERE id = ?", (past, user["id"]))
    assert login(http, "ana@example.com", "a brand new secret").status_code == 200


def test_sign_in_is_rate_limited_per_address(api):
    http, _, _, state = api
    state["settings"] = dataclasses.replace(state["settings"], rate_limit_login_per_min=2)
    codes = [login(http, "x@example.com", "whatever pass").status_code for _ in range(3)]
    assert codes == [401, 401, 429]


def test_signup_closed_by_default_and_open_when_allowed(api):
    http, svc, _, state = api
    assert http.get("/v1/auth/options").json() == {
        "auth_enabled": True,
        "signup": False,
        "password_min": 10,
        "password_max": 256,
    }
    body = {"email": "ben@example.com", "name": "Ben", "password": PASSWORD}
    closed = http.post("/v1/auth/register", json=body)
    assert closed.status_code == 403 and "ask an admin" in closed.json()["error"]["message"]
    state["settings"] = dataclasses.replace(state["settings"], allow_signup=True)
    assert http.get("/v1/auth/options").json()["signup"] is True
    res = http.post("/v1/auth/register", json=body)
    assert res.status_code == 201 and res.json()["user"]["role"] == "user"
    assert http.get("/v1/me", headers=bearer(res.json()["token"])).json()["workspaces"][0]["name"] == "Ben's workspace"
    assert http.post("/v1/auth/register", json=body).status_code == 409
    weak = http.post("/v1/auth/register", json={**body, "email": "c@example.com", "password": "short"})
    assert weak.status_code == 422
    bad = http.post("/v1/auth/register", json={**body, "email": "not-an-email"})
    assert bad.status_code == 422 and "email" in bad.json()["error"]["message"]
    assert svc.repos.audit.list(action="auth.register", outcome="ok")["total"] == 1


def test_logout_ends_the_session(api):
    http, _, _, _ = api
    make_user(http, "ana@example.com", "Ana")
    tok = token(http, "ana@example.com")
    assert http.post("/v1/auth/logout", headers=bearer(tok)).status_code == 200
    res = http.get("/v1/me", headers=bearer(tok))
    assert res.status_code == 401 and "sign in again" in res.json()["error"]["message"]
    assert http.post("/v1/auth/logout", headers=bearer(BOOT)).status_code == 400


def test_expired_session_is_refused(api):
    http, svc, _, _ = api
    make_user(http, "ana@example.com", "Ana")
    tok = token(http, "ana@example.com")
    svc.repos.db.execute("UPDATE sessions SET expires_at = '2000-01-01T00:00:00+00:00'")
    assert http.get("/v1/me", headers=bearer(tok)).status_code == 401
    assert http.get("/v1/me", headers=bearer("hrs_made_up")).status_code == 401


def test_password_change_ends_other_sessions(api):
    http, _, _, _ = api
    make_user(http, "ana@example.com", "Ana")
    laptop, phone = token(http, "ana@example.com"), token(http, "ana@example.com")
    wrong = http.post(
        "/v1/auth/password",
        json={"current_password": "nope nope nope", "new_password": "x" * 12},
        headers=bearer(laptop),
    )
    assert wrong.status_code == 403
    weak = http.post(
        "/v1/auth/password", json={"current_password": PASSWORD, "new_password": "short"}, headers=bearer(laptop)
    )
    assert weak.status_code == 422
    res = http.post(
        "/v1/auth/password",
        json={"current_password": PASSWORD, "new_password": "another long secret"},
        headers=bearer(laptop),
    )
    assert res.status_code == 200 and res.json()["sessions_ended"] == 2
    assert http.get("/v1/me", headers=bearer(phone)).status_code == 401
    assert http.get("/v1/me", headers=bearer(res.json()["token"])).status_code == 200  # this device stays in
    assert login(http, "ana@example.com").status_code == 401
    assert login(http, "ana@example.com", "another long secret").status_code == 200


def test_disabled_user_is_refused_everywhere(api):
    http, _, _, _ = api
    user = make_user(http, "ana@example.com", "Ana")
    tok = token(http, "ana@example.com")
    key = http.post("/v1/auth/api-keys", json={"name": "laptop"}, headers=bearer(tok)).json()["key"]
    assert http.get("/v1/me", headers=bearer(key)).status_code == 200
    res = http.patch(f"/v1/admin/users/{user['id']}", json={"disabled": True}, headers=bearer(BOOT))
    assert res.status_code == 200 and res.json()["disabled_at"]
    assert http.get("/v1/me", headers=bearer(tok)).status_code == 401
    assert http.get("/v1/me", headers=bearer(key)).status_code == 401
    assert login(http, "ana@example.com").status_code == 403
    http.patch(f"/v1/admin/users/{user['id']}", json={"disabled": False}, headers=bearer(BOOT))
    assert login(http, "ana@example.com").status_code == 200
    assert http.get("/v1/me", headers=bearer(key)).status_code == 401  # revoked keys stay revoked


def test_last_admin_is_kept(api):
    http, _, _, _ = api
    root = make_user(http, "root@example.com", "Root", role="admin")
    for change in ({"role": "user"}, {"disabled": True}):
        res = http.patch(f"/v1/admin/users/{root['id']}", json=change, headers=bearer(BOOT))
        assert res.status_code == 409 and "last admin" in res.json()["error"]["message"]
    make_user(http, "second@example.com", "Second", role="admin")
    assert http.patch(f"/v1/admin/users/{root['id']}", json={"role": "user"}, headers=bearer(BOOT)).status_code == 200
    assert http.patch("/v1/admin/users/usr_none", json={"role": "user"}, headers=bearer(BOOT)).status_code == 404


def test_own_api_keys(api):
    http, _, _, _ = api
    ana = make_user(http, "ana@example.com", "Ana")
    make_user(http, "ben@example.com", "Ben")
    ana_tok, ben_tok = token(http, "ana@example.com"), token(http, "ben@example.com")
    created = http.post("/v1/auth/api-keys", json={"name": "script"}, headers=bearer(ana_tok)).json()
    assert created["user_id"] == ana["id"] and created["role"] == "user" and created["key"].startswith("hrr_")
    me = http.get("/v1/me", headers=bearer(created["key"])).json()
    assert me["kind"] == "api_key" and me["id"] == ana["id"] and me["user"]["email"] == "ana@example.com"
    assert http.get("/v1/auth/api-keys", headers=bearer(ben_tok)).json()["total"] == 0
    assert http.delete(f"/v1/auth/api-keys/{created['id']}", headers=bearer(ben_tok)).status_code == 404
    assert http.delete(f"/v1/auth/api-keys/{created['id']}", headers=bearer(ana_tok)).status_code == 200
    assert http.get("/v1/me", headers=bearer(created["key"])).status_code == 401
    assert http.get("/v1/auth/api-keys", headers=bearer(BOOT)).status_code == 400  # the bootstrap admin has no account
    # admin keys for a user; never above the user's role
    res = http.post(
        "/v1/admin/api-keys", json={"name": "k", "role": "admin", "user_id": ana["id"]}, headers=bearer(BOOT)
    )
    assert res.status_code == 409
    res = http.post("/v1/admin/api-keys", json={"name": "k", "user_id": ana["id"]}, headers=bearer(BOOT))
    assert res.status_code == 201 and res.json()["user_id"] == ana["id"]
    assert (
        http.post("/v1/admin/api-keys", json={"name": "k", "user_id": "usr_x"}, headers=bearer(BOOT)).status_code == 404
    )


def test_key_without_user_gets_a_shared_service_user(api):
    http, svc, _, _ = api
    row = http.post("/v1/admin/api-keys", json={"name": "ci"}, headers=bearer(BOOT)).json()
    assert row["user_id"] and svc.repos.workspaces.member_role(SHARED_WORKSPACE, row["user_id"]) == "editor"
    me = http.get("/v1/me", headers=bearer(row["key"])).json()
    assert me["default_workspace"] == SHARED_WORKSPACE and me["user"]["email"] is None


# ------------------------------------------------------------------ workspaces


def test_workspaces_and_members(api):
    http, svc, _, _ = api
    ana = make_user(http, "ana@example.com", "Ana")
    ben = make_user(http, "ben@example.com", "Ben")
    a, b = token(http, "ana@example.com"), token(http, "ben@example.com")

    team = http.post("/v1/workspaces", json={"name": "  Rail   team "}, headers=bearer(a)).json()
    assert team["name"] == "Rail team" and team["role"] == "owner"
    wid = team["id"]
    assert http.get(f"/v1/workspaces/{wid}", headers=bearer(b)).status_code == 404  # not a member

    add = http.put(f"/v1/workspaces/{wid}/members", json={"email": "BEN@example.com"}, headers=bearer(a))
    assert add.status_code == 200
    assert {m["user_id"]: m["role"] for m in add.json()["member_list"]} == {ana["id"]: "owner", ben["id"]: "viewer"}
    assert [w["id"] for w in http.get("/v1/workspaces", headers=bearer(b)).json()["workspaces"]][-1] == wid
    detail = http.get(f"/v1/workspaces/{wid}", headers=bearer(b)).json()
    assert detail["role"] == "viewer" and detail["members"] == 2

    # a viewer cannot manage
    assert http.patch(f"/v1/workspaces/{wid}", json={"name": "x"}, headers=bearer(b)).status_code == 403
    assert (
        http.put(f"/v1/workspaces/{wid}/members", json={"email": "ana@example.com"}, headers=bearer(b)).status_code
        == 403
    )
    # the last owner stays
    res = http.put(f"/v1/workspaces/{wid}/members", json={"user_id": ana["id"], "role": "editor"}, headers=bearer(a))
    assert res.status_code == 409
    assert http.delete(f"/v1/workspaces/{wid}/members/{ana['id']}", headers=bearer(a)).status_code == 409
    assert (
        http.put(f"/v1/workspaces/{wid}/members", json={"email": "nobody@example.com"}, headers=bearer(a)).status_code
        == 404
    )
    assert http.put(f"/v1/workspaces/{wid}/members", json={"role": "viewer"}, headers=bearer(a)).status_code == 422

    # a member may leave
    assert http.delete(f"/v1/workspaces/{wid}/members/{ben['id']}", headers=bearer(b)).status_code == 200
    assert http.get(f"/v1/workspaces/{wid}", headers=bearer(b)).status_code == 404

    # rename; delete only when empty; not Shared, not personal
    assert http.patch(f"/v1/workspaces/{wid}", json={"name": "Rail"}, headers=bearer(a)).json()["name"] == "Rail"
    svc.create_kb("notes", "", None, wid)
    assert http.delete(f"/v1/workspaces/{wid}", headers=bearer(a)).status_code == 409
    personal = http.get("/v1/me", headers=bearer(a)).json()["default_workspace"]
    assert http.delete(f"/v1/workspaces/{personal}", headers=bearer(a)).status_code == 409
    assert http.delete(f"/v1/workspaces/{SHARED_WORKSPACE}", headers=bearer(BOOT)).status_code == 409
    empty = http.post("/v1/workspaces", json={"name": "Scratch"}, headers=bearer(a)).json()["id"]
    assert http.delete(f"/v1/workspaces/{empty}", headers=bearer(a)).status_code == 200

    actions = {e["action"] for e in svc.repos.audit.list(limit=100)["items"]}
    assert {"workspace.create", "workspace.member.set", "workspace.member.remove", "workspace.delete"} <= actions
    # a personal workspace has one owner
    res = http.put(
        f"/v1/workspaces/{personal}/members", json={"email": "ben@example.com", "role": "owner"}, headers=bearer(a)
    )
    assert res.status_code == 409


def test_admin_sees_every_workspace(api):
    http, _, _, _ = api
    make_user(http, "ana@example.com", "Ana")
    names = [w["name"] for w in http.get("/v1/workspaces", headers=bearer(BOOT)).json()["workspaces"]]
    assert names == ["Shared", "Ana's workspace"]
