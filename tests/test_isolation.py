"""Stage 13 done-when: no user can reach another user's documents, graph, retrieval results or conversations.

Ana's knowledge base lives in her personal workspace. Ben is in no workspace of hers
and tries every route that names a knowledge base, document, job, conversation or
message, through /v1 and the deprecated unversioned aliases. Each must answer as if
the thing did not exist (404) or leave it out of lists. Cara is a viewer in Ana's
workspace: she reads and asks, but cannot change anything, and loses access the moment
she is removed. An admin reaches everything.
"""

import dataclasses

import pytest
from fastapi.testclient import TestClient

from app import accounts, auth
from app.config import get_settings
from app.llm.providers import MockProvider
from tests.test_answers import PROCEDURE_Q
from tests.test_checks_kb import RATING_A, kb  # noqa: F401  (fixture)

BOOT = "boot-admin-key-0123456789"
PASSWORD = "correct horse battery"


@pytest.fixture
def world(kb, monkeypatch):  # noqa: F811
    from app import dependencies
    from app.main import app
    from app.routers import account as account_router
    from app.routers import me as me_router

    svc, kb_id, docs = kb
    settings = dataclasses.replace(get_settings(), auth_enabled=True, rate_limit_per_min=0, rate_limit_model_per_min=0)
    for module in (auth, dependencies, me_router, accounts, account_router):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr(auth, "bootstrap_key", lambda: BOOT)
    auth.LIMITER.reset()
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    app.dependency_overrides[dependencies.get_llm] = lambda: MockProvider(
        script=["ANSWER: MP-101 applies to the TX-440 traction inverter."]
    )
    http = TestClient(app)

    tokens = {}
    for name in ("ana", "ben", "cara"):
        res = http.post(
            "/v1/admin/users",
            json={"email": f"{name}@example.com", "name": name.title(), "password": PASSWORD},
            headers=bearer(BOOT),
        )
        assert res.status_code == 201
        tokens[name] = http.post("/v1/auth/login", json={"email": f"{name}@example.com", "password": PASSWORD}).json()[
            "token"
        ]
    ana_ws = http.get("/v1/me", headers=bearer(tokens["ana"])).json()["default_workspace"]
    svc.repos.db.execute("UPDATE knowledge_bases SET workspace_id = ? WHERE id = ?", (ana_ws, kb_id))
    res = http.put(
        f"/v1/workspaces/{ana_ws}/members", json={"email": "cara@example.com"}, headers=bearer(tokens["ana"])
    )
    assert res.status_code == 200

    asked = http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q}, headers=bearer(tokens["ana"])).json()
    doc_id = docs["maint.md"]
    job_id = svc.repos.jobs.for_document(doc_id)[0]["id"]
    yield {
        "http": http,
        "svc": svc,
        "kb": kb_id,
        "ws": ana_ws,
        "doc": doc_id,
        "job": job_id,
        "conv": asked["conversation_id"],
        "msg": asked["message_id"],
        "t": tokens,
    }
    auth.LIMITER.reset()
    app.dependency_overrides.pop(dependencies.get_ingestion, None)
    app.dependency_overrides.pop(dependencies.get_llm, None)


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def named_routes(w):
    """Every route that names one of Ana's things: (method, path, json, form/files)."""
    kid, doc, job, conv, msg, ws = w["kb"], w["doc"], w["job"], w["conv"], w["msg"], w["ws"]
    return [
        ("get", f"/v1/knowledge-bases/{kid}", None),
        ("patch", f"/v1/knowledge-bases/{kid}", {"name": "mine"}),
        ("delete", f"/v1/knowledge-bases/{kid}", None),
        ("get", f"/v1/knowledge-bases/{kid}/documents", None),
        ("get", f"/v1/knowledge-bases/{kid}/graph", None),
        ("get", f"/v1/knowledge-bases/{kid}/lookup?identifier=TX-440", None),
        ("get", f"/v1/knowledge-bases?workspace_id={ws}", None),
        ("get", f"/v1/documents?kb_id={kid}", None),
        ("get", f"/v1/documents/{doc}", None),
        ("get", f"/v1/documents/{doc}/chunks", None),
        ("get", f"/v1/documents/{doc}/history", None),
        ("post", f"/v1/documents/{doc}/retry", None),
        ("post", f"/v1/documents/{doc}/reingest", None),
        ("delete", f"/v1/documents/{doc}", None),
        ("get", f"/v1/jobs/{job}", None),
        ("post", "/v1/retrieval/search", {"query": "TX-440", "kb_id": kid}),
        ("post", "/v1/answers", {"question": PROCEDURE_Q, "kb_id": kid}),
        ("post", f"/v1/kb/{kid}/ask", {"question": PROCEDURE_Q}),
        ("get", f"/v1/conversations/{conv}", None),
        ("patch", f"/v1/conversations/{conv}", {"title": "mine"}),
        ("delete", f"/v1/conversations/{conv}", None),
        ("get", f"/v1/messages/{msg}", None),
        ("post", f"/v1/messages/{msg}/feedback", {"rating": "down"}),
        ("post", f"/v1/messages/{msg}/report", {"comment": "x"}),
        ("get", f"/v1/workspaces/{ws}", None),
        ("patch", f"/v1/workspaces/{ws}", {"name": "mine"}),
        ("put", f"/v1/workspaces/{ws}/members", {"email": "ben@example.com", "role": "owner"}),
        ("post", "/v1/knowledge-bases", {"name": "planted", "workspace_id": ws}),
        # the deprecated unversioned aliases go through the same checks
        ("get", f"/knowledge-bases/{kid}", None),
        ("get", f"/documents/{doc}/chunks", None),
        ("post", "/retrieval/search", {"query": "TX-440", "kb_id": kid}),
    ]


def test_an_outsider_reaches_nothing(world):
    w = world
    http, ben = w["http"], bearer(w["t"]["ben"])
    for method, path, body in named_routes(w):
        res = http.request(method, path, json=body, headers=ben)
        assert res.status_code == 404, (method, path, res.status_code, res.text)
    upload = http.post(
        "/v1/documents", data={"kb_id": w["kb"]}, files={"file": ("x.md", RATING_A, "text/markdown")}, headers=ben
    )
    assert upload.status_code == 404

    # lists leave Ana's things out
    assert all(k["id"] != w["kb"] for k in http.get("/v1/knowledge-bases", headers=ben).json()["knowledge_bases"])
    assert http.get("/v1/documents", headers=ben).json()["total"] == 0
    assert http.get("/v1/conversations", headers=ben).json()["total"] == 0
    assert http.get(f"/v1/conversations?kb_id={w['kb']}", headers=ben).json()["total"] == 0
    assert http.get("/v1/history", headers=ben).json()["total"] == 0
    assert [x["id"] for x in http.get("/v1/workspaces", headers=ben).json()["workspaces"]] != [w["ws"]]
    assert w["ws"] not in {x["id"] for x in http.get("/v1/me", headers=ben).json()["workspaces"]}

    # nothing changed
    svc = w["svc"]
    assert svc.repos.kbs.get(w["kb"])["name"] == "ops" and svc.repos.documents.get(w["doc"])["status"] == "completed"
    assert svc.repos.conversations.get(w["conv"])["title"] != "mine"
    assert svc.repos.workspaces.member_role(w["ws"], svc.repos.users.by_email("ben@example.com")["id"]) is None
    assert svc.repos.feedback.for_message(w["msg"]) == []


def test_names_do_not_leak_across_workspaces(world):
    http, ben = world["http"], bearer(world["t"]["ben"])
    res = http.post("/v1/knowledge-bases", json={"name": "ops"}, headers=ben)  # Ana's KB has this name
    assert res.status_code == 201 and res.json()["workspace_id"] != world["ws"]


def test_document_ids_from_another_kb_are_never_searched(world):
    w = world
    http, ben = w["http"], bearer(w["t"]["ben"])
    own = http.post("/v1/knowledge-bases", json={"name": "mine"}, headers=ben).json()["id"]
    res = http.post(
        "/v1/retrieval/search", json={"query": "TX-440", "kb_id": own, "document_ids": [w["doc"]]}, headers=ben
    )
    assert res.status_code == 200 and res.json()["evidence"] == []
    assert any(w["doc"] in warning for warning in res.json()["warnings"])
    answer = http.post(
        "/v1/answers", json={"question": PROCEDURE_Q, "kb_id": own, "document_ids": [w["doc"]]}, headers=ben
    ).json()
    assert answer["status"] == "abstained" and answer["citations"] == []


def test_the_default_kb_is_per_workspace(world):
    w = world
    http, ben = w["http"], bearer(w["t"]["ben"])
    assert http.post("/v1/answers", json={"question": PROCEDURE_Q}, headers=ben).status_code == 404
    res = http.post("/v1/documents", files={"file": ("x.md", RATING_A, "text/markdown")}, headers=ben)
    assert res.status_code == 202
    made = w["svc"].repos.kbs.get(res.json()["document"]["kb_id"])
    assert (
        made["name"] == "default"
        and made["workspace_id"] == http.get("/v1/me", headers=ben).json()["default_workspace"]
    )


def test_a_viewer_reads_but_cannot_change(world):
    w = world
    http, cara = w["http"], bearer(w["t"]["cara"])
    for path in (
        f"/v1/knowledge-bases/{w['kb']}",
        f"/v1/knowledge-bases/{w['kb']}/graph",
        f"/v1/documents/{w['doc']}/chunks",
        f"/v1/jobs/{w['job']}",
    ):
        assert http.get(path, headers=cara).status_code == 200, path
    assert http.post("/v1/retrieval/search", json={"query": "TX-440", "kb_id": w["kb"]}, headers=cara).json()[
        "evidence"
    ]
    for method, path, body in (
        ("patch", f"/v1/knowledge-bases/{w['kb']}", {"name": "x"}),
        ("delete", f"/v1/knowledge-bases/{w['kb']}", None),
        ("post", f"/v1/documents/{w['doc']}/reingest", None),
        ("delete", f"/v1/documents/{w['doc']}", None),
        ("post", "/v1/knowledge-bases", {"name": "x", "workspace_id": w["ws"]}),
        ("patch", f"/v1/workspaces/{w['ws']}", {"name": "x"}),
    ):
        res = http.request(method, path, json=body, headers=cara)
        assert res.status_code == 403, (method, path, res.status_code)
        assert "viewer" in res.json()["error"]["message"]
    upload = http.post(
        "/v1/documents", data={"kb_id": w["kb"]}, files={"file": ("x.md", RATING_A, "text/markdown")}, headers=cara
    )
    assert upload.status_code == 403

    # she asks in her own conversation; Ana's stays private
    mine = http.post(f"/v1/kb/{w['kb']}/ask", json={"question": PROCEDURE_Q}, headers=cara)
    assert mine.status_code == 200
    assert http.get(f"/v1/conversations/{w['conv']}", headers=cara).status_code == 404
    assert http.get("/v1/conversations", headers=cara).json()["total"] == 1

    # removed from the workspace: everything is gone at once, her own conversation included
    cara_id = w["svc"].repos.users.by_email("cara@example.com")["id"]
    assert http.delete(f"/v1/workspaces/{w['ws']}/members/{cara_id}", headers=bearer(w["t"]["ana"])).status_code == 200
    assert http.get(f"/v1/knowledge-bases/{w['kb']}", headers=cara).status_code == 404
    assert http.get(f"/v1/conversations/{mine.json()['conversation_id']}", headers=cara).status_code == 404
    assert http.get("/v1/conversations", headers=cara).json()["total"] == 0
    assert http.get("/v1/history", headers=cara).json()["total"] == 0


def test_an_editor_changes_but_does_not_delete_the_kb(world):
    w = world
    http, ana = w["http"], bearer(w["t"]["ana"])
    http.put(f"/v1/workspaces/{w['ws']}/members", json={"email": "ben@example.com", "role": "editor"}, headers=ana)
    ben = bearer(w["t"]["ben"])
    assert http.patch(f"/v1/knowledge-bases/{w['kb']}", json={"description": "x"}, headers=ben).status_code == 200
    assert http.post(f"/v1/documents/{w['doc']}/reingest", headers=ben).status_code in (200, 202, 409)
    assert http.delete(f"/v1/knowledge-bases/{w['kb']}", headers=ben).status_code == 403


def test_admin_reaches_everything_and_research_routes_are_admin_only(world):
    w = world
    http = w["http"]
    assert http.get(f"/v1/knowledge-bases/{w['kb']}", headers=bearer(BOOT)).status_code == 200
    assert http.get(f"/v1/conversations/{w['conv']}", headers=bearer(BOOT)).status_code == 200
    assert w["kb"] in {k["id"] for k in http.get("/v1/knowledge-bases", headers=bearer(BOOT)).json()["knowledge_bases"]}
    for path in ("/stats", "/graph"):
        assert http.get(path, headers=bearer(w["t"]["ben"])).status_code == 403
        assert http.get(path).status_code == 401
