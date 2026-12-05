"""Stage 11 done-when: every main workflow completes through the documented /v1 API, with auth on.

One test walks the whole product as a user and an admin would, only through HTTP:
keys, knowledge base, upload, ingestion status, retrieval, a question, a follow-up,
a streamed question, history, feedback, review, cleanup. Every response is checked
against the response schemas by FastAPI; the OpenAPI document is checked to describe
every product route, its auth schemes and its errors.
"""

import json

from tests.test_auth import BOOT, api, bearer, make_key  # noqa: F401  (fixture)
from tests.test_checks_kb import RATING_A, RATING_B, kb  # noqa: F401  (fixture)


def test_complete_workflow(api):  # noqa: F811
    http, svc, _, state = api
    user = make_key(http, "analyst")["key"]
    h = bearer(user)

    # knowledge base with answer defaults
    created = http.post("/v1/knowledge-bases", json={"name": "fleet", "settings": {"top_k": 8}}, headers=h).json()
    kb_id = created["id"]

    # upload, then follow ingestion
    ids = []
    for name, data in (("sheet-a.md", RATING_A), ("sheet-b.md", RATING_B)):
        res = http.post(
            "/v1/documents", data={"kb_id": kb_id}, files={"file": (name, data, "text/markdown")}, headers=h
        )
        assert res.status_code == 202 and res.json()["document"]["status"] == "pending"
        ids.append(res.json()["document"]["id"])
    dup = http.post(
        "/v1/documents", data={"kb_id": kb_id}, files={"file": ("x.md", RATING_A, "text/markdown")}, headers=h
    )
    assert dup.status_code == 200 and dup.json()["duplicate"] is True
    assert svc.run_pending() == 2
    job = http.get(f"/v1/documents/{ids[0]}", headers=h).json()["jobs"][0]
    assert http.get(f"/v1/jobs/{job['id']}", headers=h).json()["status"] == "completed"
    docs = http.get(f"/v1/knowledge-bases/{kb_id}/documents", headers=h).json()
    assert docs["total"] == 2 and {d["status"] for d in docs["documents"]} == {"completed"}

    # retrieval without the model
    hits = http.post("/v1/retrieval/search", json={"kb_id": kb_id, "query": "TX-440 rating"}, headers=h).json()
    assert {e["source"]["document_id"] for e in hits["evidence"]} == set(ids)

    # a question: the two sheets disagree, the answer says so and cites both
    from app import dependencies
    from app.llm.providers import MockProvider
    from app.main import app

    app.dependency_overrides[dependencies.get_llm] = lambda: MockProvider(
        script=["ANSWER: The TX-440 has a rating of 400 kilowatts."]
    )
    first = http.post(f"/v1/kb/{kb_id}/ask", json={"question": "What is the rating of the TX-440 inverter?"}, headers=h)
    assert first.status_code == 200, first.text
    first = first.json()
    assert first["status"] == "conflict" and first["multi_document"] and first["limits"]["top_k"] == 8

    # a follow-up in the same conversation, streamed
    res = http.post(
        f"/v1/kb/{kb_id}/ask",
        json={"question": "Which sheet says that?", "conversation_id": first["conversation_id"], "stream": True},
        headers=h,
    )
    blocks = [b for b in res.text.strip().split("\n\n") if b.startswith("event:")]
    final = json.loads(blocks[-1].split("data: ", 1)[1])
    assert blocks[-1].startswith("event: answer") and final["context_from"] == first["message_id"]

    # history, feedback, review
    history = http.get("/v1/history", headers=h).json()
    assert history["total"] == 2
    http.post(f"/v1/messages/{first['message_id']}/feedback", json={"rating": "up"}, headers=h)
    report = http.post(f"/v1/messages/{final['message_id']}/report", json={"comment": "which sheet?"}, headers=h).json()
    queue = http.get("/v1/admin/feedback", params={"status": "open"}, headers=bearer(BOOT)).json()
    assert [f["id"] for f in queue["feedback"]] == [report["id"]]
    http.patch(f"/v1/admin/feedback/{report['id']}", json={"status": "reviewed"}, headers=bearer(BOOT))

    # admin reads the trace of the first answer
    trace = http.get(f"/v1/traces/{first['answer_id']}", headers=bearer(BOOT)).json()
    assert trace["status"] == "conflict" and trace["record"]["prompts"]

    # cleanup
    assert http.delete(f"/v1/conversations/{first['conversation_id']}", headers=h).json()["messages_removed"] == 2
    # deleting a knowledge base needs the owner role in its workspace; the analyst is an editor of Shared
    assert http.delete(f"/v1/knowledge-bases/{kb_id}", headers=h).status_code == 403
    out = http.delete(f"/v1/knowledge-bases/{kb_id}", headers=bearer(BOOT)).json()
    assert out["documents_removed"] == 2
    assert http.get(f"/v1/knowledge-bases/{kb_id}", headers=h).status_code == 404


def test_openapi_documents_the_product_api(api):  # noqa: F811
    http, _, _, _ = api
    schema = http.get("/openapi.json").json()
    paths = schema["paths"]
    expected = {
        ("post", "/v1/knowledge-bases"), ("get", "/v1/knowledge-bases"), ("patch", "/v1/knowledge-bases/{kb_id}"),
        ("delete", "/v1/knowledge-bases/{kb_id}"), ("get", "/v1/knowledge-bases/{kb_id}/documents"),
        ("post", "/v1/documents"), ("get", "/v1/jobs/{job_id}"), ("post", "/v1/retrieval/search"),
        ("post", "/v1/answers"), ("post", "/v1/kb/{kb_id}/ask"), ("get", "/v1/conversations"),
        ("get", "/v1/conversations/{conversation_id}"), ("get", "/v1/history"),
        ("post", "/v1/messages/{message_id}/feedback"), ("post", "/v1/messages/{message_id}/report"),
        ("get", "/v1/admin/feedback"), ("post", "/v1/admin/api-keys"), ("delete", "/v1/admin/api-keys/{key_id}"),
    }  # fmt: skip
    for method, path in expected:
        op = paths[path][method]
        assert {"401", "422", "429"} <= set(op["responses"]), (method, path)
        assert op.get("security"), (method, path)
        ok = next(code for code in op["responses"] if code.startswith("2"))
        assert "$ref" in json.dumps(op["responses"][ok]), (method, path)  # a typed response body
    schemes = schema["components"]["securitySchemes"]
    assert {s["type"] for s in schemes.values()} == {"http", "apiKey"}
    ask = paths["/v1/kb/{kb_id}/ask"]["post"]["responses"]
    assert "text/event-stream" in ask["200"]["content"] and {"502", "503", "504"} <= set(ask)
    assert "403" in paths["/v1/admin/api-keys"]["post"]["responses"]
    answer = schema["components"]["schemas"]["AnswerOut"]
    assert {"answer", "status", "reason", "facts", "uncertain", "citations"} <= set(answer["required"])
