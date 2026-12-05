"""Stage 11 step 4: API keys, roles, conversation ownership, rate limits."""

import dataclasses

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import auth
from app.config import SettingsError, get_settings, load_settings
from app.llm.providers import MockProvider
from tests.test_answers import PROCEDURE_Q
from tests.test_checks_kb import kb  # noqa: F401  (fixture)

BOOT = "boot-admin-key-0123456789"


@pytest.fixture
def api(kb, monkeypatch):  # noqa: F811
    from app import dependencies
    from app.main import app

    svc, kb_id, _ = kb
    state = {
        "settings": dataclasses.replace(
            get_settings(),
            auth_enabled=True,
            enable_debug_routes=True,
            rate_limit_per_min=0,
            rate_limit_model_per_min=0,
        )
    }
    monkeypatch.setattr(auth, "get_settings", lambda: state["settings"])
    monkeypatch.setattr(dependencies, "get_settings", lambda: state["settings"])
    from app.routers import me as me_router

    monkeypatch.setattr(me_router, "get_settings", lambda: state["settings"])
    monkeypatch.setattr(auth, "bootstrap_key", lambda: BOOT)
    auth.LIMITER.reset()
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    app.dependency_overrides[dependencies.get_llm] = lambda: MockProvider(
        script=["ANSWER: MP-101 applies to the TX-440 traction inverter."]
    )
    yield TestClient(app), svc, kb_id, state
    auth.LIMITER.reset()
    app.dependency_overrides.pop(dependencies.get_ingestion, None)
    app.dependency_overrides.pop(dependencies.get_llm, None)


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


def make_key(http, name, role="user"):
    res = http.post("/v1/admin/api-keys", json={"name": name, "role": role}, headers=bearer(BOOT))
    assert res.status_code == 201, res.text
    return res.json()


def test_keys_are_required_and_checked(api):
    http, _, _, _ = api
    res = http.get("/v1/knowledge-bases")
    assert res.status_code == 401 and res.headers["WWW-Authenticate"] == "Bearer"
    assert res.json()["error"]["code"]
    assert http.get("/v1/knowledge-bases", headers=bearer("hrr_wrong")).status_code == 401
    assert http.get("/knowledge-bases").status_code == 401  # legacy aliases are guarded too
    assert http.get("/health").status_code == 200  # liveness stays open
    assert http.get("/v1/knowledge-bases", headers=bearer(BOOT)).status_code == 200
    assert http.get("/v1/knowledge-bases", headers={"X-API-Key": BOOT}).status_code == 200


def test_key_lifecycle(api):
    http, svc, _, _ = api
    created = make_key(http, "alice")
    key = created["key"]
    assert key.startswith("hrr_") and created["role"] == "user" and created["prefix"] == key[:12]
    stored = svc.repos.db.one("SELECT key_hash FROM api_keys WHERE id = ?", (created["id"],))["key_hash"]
    assert key not in stored and len(stored) == 64
    assert http.get("/v1/knowledge-bases", headers=bearer(key)).status_code == 200
    assert svc.repos.api_keys.get(created["id"])["last_used_at"]
    listed = http.get("/v1/admin/api-keys", headers=bearer(BOOT)).json()
    assert listed["total"] == 1 and "key" not in listed["api_keys"][0] and "key_hash" not in listed["api_keys"][0]
    assert http.post("/v1/admin/api-keys", json={"name": "x", "role": "root"}, headers=bearer(BOOT)).status_code == 422
    res = http.delete(f"/v1/admin/api-keys/{created['id']}", headers=bearer(BOOT))
    assert res.status_code == 200 and res.json()["revoked_at"]
    assert http.get("/v1/knowledge-bases", headers=bearer(key)).status_code == 401
    assert http.delete("/v1/admin/api-keys/key_missing", headers=bearer(BOOT)).status_code == 404


def test_roles(api):
    http, _, kb_id, _ = api
    user = make_key(http, "alice")["key"]
    admin = make_key(http, "ops", "admin")["key"]
    assert http.get("/v1/admin/api-keys", headers=bearer(user)).status_code == 403
    assert http.post("/v1/admin/api-keys", json={"name": "x"}, headers=bearer(user)).status_code == 403
    for path in ("/v1/traces", "/v1/llm/usage"):
        assert http.get(path, headers=bearer(user)).status_code == 403
        assert http.get(path, headers=bearer(admin)).status_code == 200
    assert (
        http.post("/v1/retrieval/debug", json={"query": "q", "kb_id": kb_id}, headers=bearer(user)).status_code == 403
    )
    # users run the product workflow
    assert http.post("/v1/knowledge-bases", json={"name": "mine"}, headers=bearer(user)).status_code == 201
    res = http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q}, headers=bearer(user))
    assert res.status_code == 200 and res.json()["status"] == "answered"


def test_conversations_are_private_to_their_owner(api):
    http, _, kb_id, _ = api
    alice_row = make_key(http, "alice")
    alice, bob = alice_row["key"], make_key(http, "bob")["key"]
    conv = http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q}, headers=bearer(alice)).json()
    cid = conv["conversation_id"]
    assert http.get(f"/v1/conversations/{cid}", headers=bearer(alice)).status_code == 200
    for method, path, body in (
        ("get", f"/v1/conversations/{cid}", None),
        ("patch", f"/v1/conversations/{cid}", {"title": "mine now"}),
        ("delete", f"/v1/conversations/{cid}", None),
    ):
        assert http.request(method, path, json=body, headers=bearer(bob)).status_code == 404
    res = http.post(f"/v1/kb/{kb_id}/ask", json={"question": "q", "conversation_id": cid}, headers=bearer(bob))
    assert res.status_code == 404
    assert http.get("/v1/conversations", headers=bearer(bob)).json()["total"] == 0
    assert http.get("/v1/conversations", headers=bearer(alice)).json()["total"] == 1
    assert http.get("/v1/conversations", headers=bearer(BOOT)).json()["total"] == 1  # admins see all
    assert http.get(f"/v1/conversations/{cid}", headers=bearer(BOOT)).json()["owner"] == alice_row["user_id"]


def test_rate_limits(api):
    http, _, kb_id, state = api
    key = make_key(http, "alice")["key"]
    other = make_key(http, "bob")["key"]
    state["settings"] = dataclasses.replace(state["settings"], rate_limit_model_per_min=2)
    body = {"question": PROCEDURE_Q, "kb_id": kb_id}
    assert [http.post("/v1/answers", json=body, headers=bearer(key)).status_code for _ in range(2)] == [200, 200]
    res = http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q}, headers=bearer(key))
    assert res.status_code == 429 and int(res.headers["Retry-After"]) >= 1 and res.headers["X-RateLimit-Limit"] == "2"
    assert http.get("/v1/knowledge-bases", headers=bearer(key)).status_code == 200  # other requests still pass
    assert http.post("/v1/answers", json=body, headers=bearer(other)).status_code == 200  # per caller
    state["settings"] = dataclasses.replace(state["settings"], rate_limit_per_min=3)
    auth.LIMITER.reset()
    codes = [http.get("/v1/knowledge-bases", headers=bearer(key)).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_rate_limiter_window_and_memory():
    clock = {"t": 0.0}
    limiter = auth.RateLimiter(window_s=60, max_callers=2, clock=lambda: clock["t"])
    for _ in range(2):
        limiter.hit("all", "a", 2)
    with pytest.raises(HTTPException) as err:
        limiter.hit("all", "a", 2)
    assert err.value.status_code == 429 and err.value.headers["Retry-After"] == "60"
    clock["t"] = 30
    with pytest.raises(HTTPException):
        limiter.hit("all", "a", 2)
    clock["t"] = 60.5
    limiter.hit("all", "a", 2)  # the first hits left the window
    limiter.hit("all", "b", 2)
    limiter.hit("all", "c", 2)
    assert len(limiter._hits) == 2  # least recently used caller dropped
    limiter.hit("all", "z", 0)  # 0 = off


def test_auth_off_is_anonymous_admin(api):
    http, _, kb_id, state = api
    state["settings"] = dataclasses.replace(state["settings"], auth_enabled=False)
    assert http.get("/v1/admin/api-keys").status_code == 200
    conv = http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q}).json()
    assert http.get(f"/v1/conversations/{conv['conversation_id']}").json()["owner"] == "anonymous"


def test_auth_settings():
    assert load_settings({}).auth_enabled is False
    assert load_settings({"APP_ENV": "prod", "LLM_PROVIDER": "groq"}).auth_enabled is True
    with pytest.raises(SettingsError, match="AUTH_ENABLED"):
        load_settings({"APP_ENV": "prod", "LLM_PROVIDER": "groq", "AUTH_ENABLED": "false"})
    with pytest.raises(SettingsError):
        load_settings({"RATE_LIMIT_PER_MIN": "-1"})
    auth.bootstrap_key.cache_clear()


def test_me_reports_the_caller_and_features(api):  # noqa: F811
    http, _, _, _ = api
    user = make_key(http, "alice")["key"]
    me = http.get("/v1/me", headers=bearer(user)).json()
    assert me["role"] == "user" and me["name"] == "alice" and me["server"]["auth_enabled"] is True
    assert me["server"]["debug_routes"] is False  # not offered to users
    admin = http.get("/v1/me", headers=bearer(BOOT)).json()
    assert admin["role"] == "admin" and admin["server"]["debug_routes"] is True
    assert http.get("/v1/me").status_code == 401
