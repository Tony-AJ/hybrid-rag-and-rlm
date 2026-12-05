"""Stage 11 step 1: knowledge-base management, document listing, /v1 versioning."""

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.llm.providers import MockProvider
from app.storage.db import MIGRATIONS, Database
from tests.test_answers import PROCEDURE_Q
from tests.test_checks_kb import MAINT, RATING_A
from tests.test_ingestion import FakeEmbedder
from tests.test_ingestion_e2e import build


@pytest.fixture
def api(tmp_path):
    from app import dependencies
    from app.main import app

    svc = build(tmp_path, embedder=FakeEmbedder(dim=256))
    provider = {"p": MockProvider(script=["ANSWER: MP-101 applies to the TX-440 traction inverter."])}
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    app.dependency_overrides[dependencies.get_llm] = lambda: provider["p"]
    yield TestClient(app), svc, provider
    app.dependency_overrides.pop(dependencies.get_ingestion, None)
    app.dependency_overrides.pop(dependencies.get_llm, None)


def upload(http, svc, kb_id, name, data):
    res = http.post("/v1/documents", data={"kb_id": kb_id}, files={"file": (name, data, "text/markdown")})
    assert res.status_code == 202, res.text
    svc.run_pending()
    return res.json()["document"]["id"]


def test_create_list_get_update(api):
    http, _, _ = api
    res = http.post("/v1/knowledge-bases", json={"name": "ops", "description": "d", "settings": {"top_k": 3}})
    assert res.status_code == 201 and res.json()["settings"] == {"top_k": 3}
    kb_id = res.json()["id"]
    assert res.json()["updated_at"] == res.json()["created_at"]
    for bad in ({"name": "x", "settings": {"nope": 1}}, {"name": "x", "settings": {"top_k": 0}}, {"name": ""}):
        assert http.post("/v1/knowledge-bases", json=bad).status_code == 422
    assert http.post("/v1/knowledge-bases", json={"name": "ops"}).status_code == 409
    for i in range(3):
        http.post("/v1/knowledge-bases", json={"name": f"kb{i}"})
    page = http.get("/v1/knowledge-bases", params={"limit": 2, "offset": 1}).json()
    assert page["total"] == 4 and page["count"] == 2 and [k["name"] for k in page["knowledge_bases"]] == ["kb0", "kb1"]
    assert http.get("/v1/knowledge-bases", params={"limit": 0}).status_code == 422

    res = http.patch(f"/v1/knowledge-bases/{kb_id}", json={"name": "operations", "settings": {"verify": False}})
    assert res.status_code == 200 and res.json()["name"] == "operations"
    assert res.json()["settings"] == {"verify": False} and res.json()["description"] == "d"
    assert http.patch(f"/v1/knowledge-bases/{kb_id}", json={"name": "kb0"}).status_code == 409
    assert http.patch(f"/v1/knowledge-bases/{kb_id}", json={"name": " "}).status_code == 400
    assert http.patch(f"/v1/knowledge-bases/{kb_id}", json={"owner": "x"}).status_code == 422
    assert http.patch("/v1/knowledge-bases/kb_missing", json={"name": "z"}).status_code == 404
    same = http.patch(f"/v1/knowledge-bases/{kb_id}", json={}).json()
    assert same["name"] == "operations" and http.get(f"/v1/knowledge-bases/{kb_id}").json()["stats"]["vectors"] == 0


def test_kb_settings_are_answer_defaults(api):
    http, svc, _ = api
    kb_id = http.post("/v1/knowledge-bases", json={"name": "ops", "settings": {"verify": False}}).json()["id"]
    upload(http, svc, kb_id, "maint.md", MAINT)
    body = {"question": PROCEDURE_Q, "kb_id": kb_id}
    res = http.post("/v1/answers", json=body).json()
    assert res["checks"]["applied"] is False  # KB setting
    res = http.post("/v1/answers", json={**body, "verify": True}).json()
    assert res["checks"]["applied"] is True  # the request wins
    http.patch(f"/v1/knowledge-bases/{kb_id}", json={"settings": {"top_k": 2}})
    res = http.post("/v1/answers", json=body).json()
    assert res["limits"]["top_k"] == 2 and res["checks"]["applied"] is True  # settings replaced


def test_documents_paging_and_filters(api):
    http, svc, _ = api
    kb_id = http.post("/v1/knowledge-bases", json={"name": "ops"}).json()["id"]
    a = upload(http, svc, kb_id, "maint.md", MAINT)
    b = upload(http, svc, kb_id, "a.md", RATING_A)
    svc.repos.documents.update(b, status="failed", error="x")
    page = http.get(f"/v1/knowledge-bases/{kb_id}/documents", params={"status": "completed"}).json()
    assert page["total"] == 1 and page["documents"][0]["id"] == a and page["documents"][0]["stale"] == []
    page = http.get("/v1/documents", params={"kb_id": kb_id, "limit": 1, "offset": 1}).json()
    assert page["total"] == 2 and page["count"] == 1 and page["documents"][0]["id"] == b
    assert http.get("/v1/documents", params={"status": "bogus"}).status_code == 422
    assert http.get("/v1/knowledge-bases/kb_missing/documents").status_code == 404


def test_delete_knowledge_base(api, tmp_path):
    http, svc, _ = api
    kb_id = http.post("/v1/knowledge-bases", json={"name": "ops"}).json()["id"]
    keep = http.post("/v1/knowledge-bases", json={"name": "keep"}).json()["id"]
    upload(http, svc, kb_id, "maint.md", MAINT)
    upload(http, svc, kb_id, "a.md", RATING_A)
    other = upload(http, svc, keep, "maint.md", MAINT)
    assert http.post("/v1/answers", json={"question": PROCEDURE_Q, "kb_id": kb_id}).status_code == 200
    assert svc.repos.traces.list(kb_id)["total"] == 1
    folder = Path(svc.upload_dir) / kb_id
    assert folder.is_dir() and svc.vectors.count(kb_id) > 0

    doc = svc.repos.documents.list(kb_id)[0]
    svc.repos.documents.update(doc["id"], status="processing")
    assert http.delete(f"/v1/knowledge-bases/{kb_id}").status_code == 409
    svc.repos.documents.update(doc["id"], status="completed")

    res = http.delete(f"/v1/knowledge-bases/{kb_id}")
    assert res.status_code == 200, res.text
    out = res.json()
    assert out["documents_removed"] == 2 and out["chunks_removed"] > 0 and out["vectors_removed"] > 0
    assert out["entities_removed"] > 0 and out["traces_removed"] == 1
    assert http.get(f"/v1/knowledge-bases/{kb_id}").status_code == 404
    assert not folder.exists() and svc.vectors.count(kb_id) == 0
    db = svc.repos.db
    for table in ("documents", "chunks", "entities", "relations"):
        assert db.one(f"SELECT COUNT(*) AS n FROM {table} WHERE kb_id = ?", (kb_id,))["n"] == 0
    # the other knowledge base is untouched
    assert svc.repos.documents.get(other)["status"] == "completed" and svc.vectors.count(keep) > 0
    assert http.delete(f"/v1/knowledge-bases/{kb_id}").status_code == 404
    # the name is free again
    assert http.post("/v1/knowledge-bases", json={"name": "ops"}).status_code == 201


def test_versioned_and_legacy_paths(api):
    http, _, _ = api
    res = http.get("/knowledge-bases")
    assert res.status_code == 200 and res.headers["Deprecation"] == "true"
    assert res.headers["Link"] == '</v1/knowledge-bases>; rel="successor-version"'
    res = http.get("/v1/knowledge-bases")
    assert "Deprecation" not in res.headers
    assert "Deprecation" not in http.get("/health").headers
    schema = http.get("/openapi.json").json()
    paths = set(schema["paths"])
    assert {"/v1/answers", "/v1/knowledge-bases/{kb_id}", "/v1/documents", "/v1/retrieval/search"} <= paths
    assert not any(p.startswith(("/answers", "/documents", "/knowledge-bases")) for p in paths)
    assert schema["info"]["version"] == "1.0.0"


def test_migration_from_schema_3(tmp_path):
    path = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(path)
    for script in MIGRATIONS[:3]:
        for statement in filter(None, (s.strip() for s in script.split(";"))):
            conn.execute(statement)
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, applied_at TEXT)")
    conn.executemany("INSERT INTO schema_version VALUES (?, 'x')", [(1,), (2,), (3,)])
    conn.execute("INSERT INTO knowledge_bases VALUES ('kb_1', 'old', '', 'm', 8, '2026-01-01')")
    conn.commit()
    conn.close()
    db = Database(f"sqlite:///{path.as_posix()}")
    assert db.schema_version() == len(MIGRATIONS)
    row = dict(db.one("SELECT * FROM knowledge_bases WHERE id = 'kb_1'"))
    assert row["settings"] == "{}" and row["updated_at"] == "2026-01-01"
