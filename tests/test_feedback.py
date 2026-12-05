"""Stage 11 step 3: history, ratings, unsupported-answer reports and the admin review queue."""

from tests.test_answers import PROCEDURE_Q
from tests.test_auth import BOOT, api, bearer, make_key  # noqa: F401  (fixture)
from tests.test_checks_kb import kb  # noqa: F401  (fixture)


def ask(http, kb_id, key, question=PROCEDURE_Q, conversation_id=None):
    body = {"question": question}
    if conversation_id:
        body["conversation_id"] = conversation_id
    res = http.post(f"/v1/kb/{kb_id}/ask", json=body, headers=bearer(key))
    assert res.status_code == 200, res.text
    return res.json()


def test_history(api):  # noqa: F811
    http, svc, kb_id, _ = api
    alice, bob = make_key(http, "alice")["key"], make_key(http, "bob")["key"]
    first = ask(http, kb_id, alice)
    ask(http, kb_id, alice, "And its rating?", first["conversation_id"])
    ask(http, kb_id, bob)
    mine = http.get("/v1/history", headers=bearer(alice)).json()
    assert mine["total"] == 2 and mine["messages"][0]["question"] == "And its rating?"  # newest first
    assert mine["messages"][0]["conversation_title"] == PROCEDURE_Q
    assert mine["messages"][1]["response"]["citations"]
    assert http.get("/v1/history", headers=bearer(BOOT)).json()["total"] == 3
    assert http.get("/v1/history", params={"status": "answered"}, headers=bearer(bob)).json()["total"] == 1
    assert http.get("/v1/history", params={"status": "nope"}, headers=bearer(bob)).status_code == 422
    assert http.get("/v1/history", params={"kb_id": "kb_other"}, headers=bearer(alice)).json()["total"] == 0


def test_ratings(api):  # noqa: F811
    http, svc, kb_id, _ = api
    alice, bob = make_key(http, "alice")["key"], make_key(http, "bob")["key"]
    msg = ask(http, kb_id, alice)["message_id"]
    res = http.post(f"/v1/messages/{msg}/feedback", json={"rating": "up"}, headers=bearer(alice))
    assert res.status_code == 201 and res.json()["rating"] == "up" and res.json()["status"] == "recorded"
    again = http.post(f"/v1/messages/{msg}/feedback", json={"rating": "down", "comment": "x"}, headers=bearer(alice))
    assert again.json()["id"] == res.json()["id"] and again.json()["rating"] == "down"  # replaced, not added
    assert http.post(f"/v1/messages/{msg}/feedback", json={"rating": "meh"}, headers=bearer(alice)).status_code == 422
    assert http.post(f"/v1/messages/{msg}/feedback", json={"rating": "up"}, headers=bearer(bob)).status_code == 404
    assert http.post("/v1/messages/msg_x/feedback", json={"rating": "up"}, headers=bearer(alice)).status_code == 404
    got = http.get(f"/v1/messages/{msg}", headers=bearer(alice)).json()
    assert got["answer"] and [f["rating"] for f in got["feedback"]] == ["down"]
    assert http.get(f"/v1/messages/{msg}", headers=bearer(bob)).status_code == 404
    # the conversation carries the caller's own feedback on each message, never another caller's
    conv = http.get("/v1/conversations", headers=bearer(alice)).json()["conversations"][0]["id"]
    detail = http.get(f"/v1/conversations/{conv}", headers=bearer(alice)).json()
    assert [f["rating"] for f in detail["messages"][0]["feedback"]] == ["down"]
    admin_view = http.get(f"/v1/conversations/{conv}", headers=bearer(BOOT)).json()
    assert admin_view["messages"][0]["feedback"] == []


def test_reports_and_review_queue(api):  # noqa: F811
    http, svc, kb_id, _ = api
    alice = make_key(http, "alice")["key"]
    reviewer = make_key(http, "ops", "admin")
    out = ask(http, kb_id, alice)
    msg = out["message_id"]
    body = {"comment": "MP-101 is not for this unit", "claim": out["facts"][0]["text"]}
    res = http.post(f"/v1/messages/{msg}/report", json=body, headers=bearer(alice))
    assert res.status_code == 201 and res.json()["status"] == "open" and res.json()["kind"] == "unsupported"
    report_id = res.json()["id"]
    assert http.post(f"/v1/messages/{msg}/report", json=body, headers=bearer(alice)).status_code == 409
    rating = http.post(f"/v1/messages/{msg}/feedback", json={"rating": "down"}, headers=bearer(alice)).json()

    assert http.get("/v1/admin/feedback", headers=bearer(alice)).status_code == 403
    queue = http.get("/v1/admin/feedback", params={"kind": "unsupported", "status": "open"}, headers=bearer(BOOT))
    q = queue.json()
    assert q["total"] == 1 and q["summary"] == {
        "ratings": {"up": 0, "down": 1},
        "reports": {"open": 1, "reviewed": 0, "dismissed": 0},
    }
    item = q["feedback"][0]
    assert item["id"] == report_id and item["question"] == PROCEDURE_Q and item["answer"] == out["answer"]
    assert item["trace_id"] == out["answer_id"] and item["citations"] and item["claim"] == body["claim"]

    res = http.patch(
        f"/v1/admin/feedback/{report_id}",
        json={"status": "reviewed", "note": "the source supports it"},
        headers=bearer(reviewer["key"]),
    )
    assert res.status_code == 200 and res.json()["status"] == "reviewed"
    assert res.json()["reviewed_by"] == reviewer["user_id"] and res.json()["reviewed_at"]
    assert (
        http.patch(f"/v1/admin/feedback/{rating['id']}", json={"status": "reviewed"}, headers=bearer(BOOT)).status_code
        == 409
    )
    assert http.patch("/v1/admin/feedback/fb_x", json={"status": "reviewed"}, headers=bearer(BOOT)).status_code == 404
    assert (
        http.patch(f"/v1/admin/feedback/{report_id}", json={"status": "done"}, headers=bearer(BOOT)).status_code == 422
    )
    # a reviewed report no longer blocks a new one
    assert http.post(f"/v1/messages/{msg}/report", json={}, headers=bearer(alice)).status_code == 201
    assert http.get("/v1/admin/feedback", params={"status": "open"}, headers=bearer(BOOT)).json()["total"] == 1


def test_deletes_take_feedback_with_them(api):  # noqa: F811
    http, svc, kb_id, _ = api
    alice = make_key(http, "alice")["key"]
    a, b = ask(http, kb_id, alice), ask(http, kb_id, alice)
    for out in (a, b):
        http.post(f"/v1/messages/{out['message_id']}/report", json={}, headers=bearer(alice))
    http.delete(f"/v1/conversations/{a['conversation_id']}", headers=bearer(alice))
    assert http.get("/v1/admin/feedback", headers=bearer(BOOT)).json()["total"] == 1
    out = http.delete(f"/v1/knowledge-bases/{kb_id}", headers=bearer(BOOT)).json()
    assert out["feedback_removed"] == 1 and out["messages_removed"] == 1
    assert http.get("/v1/admin/feedback", headers=bearer(BOOT)).json()["total"] == 0
