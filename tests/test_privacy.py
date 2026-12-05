"""Stage 13 step 5: log redaction, retention and purge, and erasing a user."""

import dataclasses
import logging

import pytest
from fastapi.testclient import TestClient

from app import accounts, auth, retention
from app.config import get_settings
from app.llm.providers import MockProvider
from app.reasoning import answers
from app.storage.db import SHARED_WORKSPACE
from tests.test_checks_kb import RATING_A, kb  # noqa: F401  (fixture)

BOOT = "boot-admin-key-0123456789"
PASSWORD = "correct horse battery"
OLD = "2000-01-01T00:00:00.000+00:00"


def test_logs_carry_no_question_document_or_answer_text(kb, caplog, monkeypatch):  # noqa: F811
    svc, kb_id, _ = kb
    question = "Which procedure applies to the TX-440 traction inverter, PRIVATEMARKER?"
    request = answers.request_from_settings(get_settings(), question=question, kb_id=kb_id)
    provider = MockProvider(script=["ANSWER: MP-101 applies to the TX-440 [1]. ANSWERMARKER"])
    with caplog.at_level(logging.DEBUG):
        answers.answer(svc, provider, request, answers.Trace(answers.new_id()))
    logged = " ".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
    assert "answer markers_removed" in logged  # the event is logged ...
    assert "PRIVATEMARKER" not in logged and "ANSWERMARKER" not in logged  # ... but not what it said
    assert "Traction inverter" not in logged and "chars>" in logged

    from app.reasoning import answers as module

    monkeypatch.setattr(module, "get_settings", lambda: dataclasses.replace(get_settings(), log_content=True))
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        answers.answer(svc, MockProvider(script=["ANSWER: MP-101 [1]. ANSWERMARKER"]), request, answers.Trace("x"))
    logged = " ".join(str(r.__dict__) for r in caplog.records)
    assert "PRIVATEMARKER" in logged and "ANSWERMARKER" in logged  # LOG_CONTENT=true is an explicit choice


# ------------------------------------------------------------------ retention


def _conversation(svc, kb_id, owner, stamp):
    conv = svc.repos.conversations.create(kb_id, "t", owner)
    message = svc.repos.conversations.add_message(
        {
            "conversation_id": conv["id"],
            "kb_id": kb_id,
            "question": "q",
            "effective_question": "q",
            "context_from": None,
            "answer": "a",
            "status": "answered",
            "reason": None,
            "response": {},
            "provider": None,
            "model": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": 1.0,
            "trace_id": None,
        }
    )
    svc.repos.feedback.rate({**message, "owner": owner}, owner, "up", "")
    svc.repos.db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (stamp, conv["id"]))
    return conv


def test_purge_removes_only_what_is_past_retention(kb):  # noqa: F811
    svc, kb_id, _ = kb
    repos = svc.repos
    old = _conversation(svc, kb_id, "usr_a", OLD)
    new = _conversation(svc, kb_id, "usr_a", accounts.stamp(accounts.utcnow()))
    repos.traces.save({"id": "t_old", "kb_id": kb_id, "question": "q", "status": "answered", "created_at": OLD})
    repos.traces.save({"id": "t_new", "kb_id": kb_id, "question": "q", "status": "answered"})
    repos.audit.log("auth.login")
    repos.db.execute("UPDATE audit_events SET at = ?", (OLD,))
    repos.audit.log("auth.login")
    user = repos.users.create("Ana", "user", "ana@example.com", "x")
    repos.sessions.create(user["id"], "hrs_old", OLD)
    repos.sessions.create(user["id"], "hrs_live", "2999-01-01T00:00:00+00:00")

    assert retention.purge(repos, 0, 0)["removed"] == {"sessions": 1}  # 0 keeps content and audit
    repos.sessions.create(user["id"], "hrs_old2", OLD)

    preview = retention.purge(repos, 30, 365, dry_run=True)
    assert preview["would_remove"] == {
        "feedback": 1,
        "messages": 1,
        "conversations": 1,
        "traces": 1,
        "sessions": 1,
        "audit_events": 1,
    }
    assert repos.conversations.get(old["id"]) is not None  # a dry run changes nothing

    done = retention.purge(repos, 30, 365)
    assert done["removed"]["conversations"] == 1
    assert repos.conversations.get(old["id"]) is None and repos.conversations.get(new["id"]) is not None
    assert repos.traces.get("t_old") is None and repos.traces.get("t_new") is not None
    assert repos.audit.list()["total"] == 1
    assert repos.sessions.by_token("hrs_live") is not None
    assert retention.purge(repos, 30, 365)["removed"] == {k: 0 for k in done["removed"]}


# ------------------------------------------------------------------ erasure and the admin routes


@pytest.fixture
def api(kb, monkeypatch):  # noqa: F811
    from app import dependencies
    from app.main import app
    from app.routers import account as account_router
    from app.routers import admin as admin_router
    from app.routers import me as me_router

    svc, kb_id, _ = kb
    state = {
        "settings": dataclasses.replace(
            get_settings(), auth_enabled=True, rate_limit_per_min=0, rate_limit_model_per_min=0, retention_days=30
        )
    }
    for module in (auth, dependencies, me_router, accounts, account_router, admin_router):
        monkeypatch.setattr(module, "get_settings", lambda: state["settings"])
    monkeypatch.setattr(auth, "bootstrap_key", lambda: BOOT)
    auth.LIMITER.reset()
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    app.dependency_overrides[dependencies.get_llm] = lambda: MockProvider(script=["ANSWER: MP-101 applies."])
    yield TestClient(app), svc, kb_id
    auth.LIMITER.reset()
    app.dependency_overrides.pop(dependencies.get_ingestion, None)
    app.dependency_overrides.pop(dependencies.get_llm, None)


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_erasing_a_user_removes_what_is_theirs(api):
    http, svc, shared_kb = api
    boot = bearer(BOOT)
    ana = http.post(
        "/v1/admin/users", json={"email": "ana@example.com", "name": "Ana", "password": PASSWORD}, headers=boot
    ).json()
    tok = http.post("/v1/auth/login", json={"email": "ana@example.com", "password": PASSWORD}).json()["token"]
    h = bearer(tok)
    key = http.post("/v1/auth/api-keys", json={"name": "k"}, headers=h).json()["key"]
    mine = http.post("/v1/knowledge-bases", json={"name": "notes"}, headers=h).json()
    up = http.post(
        "/v1/documents", data={"kb_id": mine["id"]}, files={"file": ("a.md", RATING_A, "text/markdown")}, headers=h
    )
    assert up.status_code == 202 and svc.run_pending() == 1
    stored = svc.repos.documents.get(up.json()["document"]["id"])["stored_path"]
    svc.repos.workspaces.set_member(SHARED_WORKSPACE, ana["id"], "viewer")
    asked = http.post(f"/v1/kb/{shared_kb}/ask", json={"question": "Which procedure?"}, headers=h).json()
    http.post(f"/v1/messages/{asked['message_id']}/feedback", json={"rating": "up"}, headers=h)

    refused = http.delete(f"/v1/admin/users/{ana['id']}", headers=boot)
    assert refused.status_code == 409 and "delete_data" in refused.json()["error"]["message"]
    out = http.delete(f"/v1/admin/users/{ana['id']}?delete_data=true", headers=boot)
    assert out.status_code == 200, out.text
    body = out.json()
    assert body["knowledge_bases"] == 1 and body["documents"] == 1 and body["conversations"] == 1
    assert body["feedback"] == 1 and body["api_keys"] == 1 and body["sessions"] == 1

    assert svc.repos.users.get(ana["id"]) is None and svc.repos.kbs.get(mine["id"]) is None
    assert svc.vectors.count(mine["id"]) == 0
    from pathlib import Path

    assert not Path(stored).exists()
    assert svc.repos.conversations.get(asked["conversation_id"]) is None
    assert svc.repos.workspaces.roles(ana["id"]) == {}
    assert svc.repos.kbs.get(shared_kb) is not None  # the shared workspace's data stays
    assert (
        http.get("/v1/me", headers=h).status_code == 401 and http.get("/v1/me", headers=bearer(key)).status_code == 401
    )
    assert http.get("/v1/admin/audit?action=user.erase", headers=boot).json()["total"] == 1
    assert http.delete(f"/v1/admin/users/{ana['id']}", headers=boot).status_code == 404


def test_erasure_keeps_admins_and_sole_owners(api):
    http, svc, _ = api
    boot = bearer(BOOT)
    root = http.post(
        "/v1/admin/users",
        json={"email": "root@example.com", "name": "Root", "role": "admin", "password": PASSWORD},
        headers=boot,
    ).json()
    assert http.delete(f"/v1/admin/users/{root['id']}", headers=boot).status_code == 409  # last admin
    tok = http.post("/v1/auth/login", json={"email": "root@example.com", "password": PASSWORD}).json()["token"]
    res = http.delete(f"/v1/admin/users/{root['id']}", headers=bearer(tok))
    assert res.status_code == 409  # not yourself either

    ben = http.post(
        "/v1/admin/users", json={"email": "ben@example.com", "name": "Ben", "password": PASSWORD}, headers=boot
    ).json()
    team = svc.repos.workspaces.create("Team", ben["id"])
    res = http.delete(f"/v1/admin/users/{ben['id']}", headers=boot)
    assert res.status_code == 409 and team["id"] in res.json()["error"]["message"]


def test_retention_routes(api):
    http, svc, kb_id = api
    _conversation(svc, kb_id, "usr_a", OLD)
    status = http.get("/v1/admin/retention", headers=bearer(BOOT)).json()
    assert status["retention_days"] == 30 and status["log_content"] is False
    assert status["would_remove"]["conversations"] == 1
    dry = http.post("/v1/admin/retention/purge", json={"dry_run": True}, headers=bearer(BOOT)).json()
    assert dry["would_remove"]["conversations"] == 1
    done = http.post("/v1/admin/retention/purge", json={}, headers=bearer(BOOT)).json()
    assert done["removed"]["conversations"] == 1
    assert http.get("/v1/admin/audit?action=retention", headers=bearer(BOOT)).json()["total"] == 1
