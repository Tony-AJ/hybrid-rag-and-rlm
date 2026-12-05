"""Stage 11 step 2: questions in conversations, follow-up context, streaming."""

import json

import pytest
from fastapi.testclient import TestClient

from app.llm import providers
from app.llm.providers import MockProvider
from app.reasoning.conversation import PREFIX, contextualise
from tests.test_answers import PROCEDURE_Q, Failing
from tests.test_checks_kb import kb  # noqa: F401  (fixture)


@pytest.fixture
def api(kb):  # noqa: F811
    from app import dependencies
    from app.main import app

    svc, kb_id, docs = kb
    state = {"p": MockProvider(script=["ANSWER: MP-101 applies to the TX-440 traction inverter."])}
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    app.dependency_overrides[dependencies.get_llm] = lambda: state["p"]
    yield TestClient(app), svc, kb_id, state
    app.dependency_overrides.pop(dependencies.get_ingestion, None)
    app.dependency_overrides.pop(dependencies.get_llm, None)


class Registry:
    def mentions(self, text):
        return {"tx"} if "TX-440" in text else set()


def test_contextualise():
    reg = Registry()
    earlier = [{"id": "m2", "question": "Who wrote it?"}, {"id": "m1", "question": "What is the TX-440?"}]
    assert contextualise("And its rating?", earlier, reg, 2000) == (
        f"And its rating?{PREFIX}What is the TX-440?)",
        "m1",
    )
    assert contextualise("Rating of the TX-440?", earlier, reg, 2000) == ("Rating of the TX-440?", None)
    assert contextualise("And its rating?", [], reg, 2000) == ("And its rating?", None)
    assert contextualise("And its rating?", [{"id": "m", "question": "Who?"}], reg, 2000) == ("And its rating?", None)
    long = [{"id": "m", "question": "TX-440 " + "x" * 1000}]
    out, used = contextualise("Why?", long, reg, 2000)
    assert used == "m" and len(out) < 600 and out.endswith("…)")
    assert contextualise("q" * 1990, long, reg, 2000) == ("q" * 1990, None)  # no room for context


def test_ask_creates_a_conversation_and_stores_the_message(api):
    http, svc, kb_id, _ = api
    res = http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q})
    assert res.status_code == 200, res.text
    out = res.json()
    assert out["status"] == "answered" and out["citations"] and out["conversation_id"] and out["message_id"]
    assert out["effective_question"] == PROCEDURE_Q and out["context_from"] is None
    conv = http.get(f"/v1/conversations/{out['conversation_id']}").json()
    assert conv["title"] == PROCEDURE_Q and conv["kb_id"] == kb_id and conv["message_count"] == 1
    msg = conv["messages"][0]
    assert msg["id"] == out["message_id"] and msg["answer"] == out["answer"] and msg["trace_id"] == out["answer_id"]
    assert msg["response"]["citations"] == out["citations"] and msg["provider"] == "mock"
    assert msg["response"]["facts"] and msg["response"]["limits"]["top_k"] == 5


def test_follow_up_uses_the_earlier_question_not_the_answer(api):
    http, svc, kb_id, state = api
    first = http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q}).json()
    conv = first["conversation_id"]
    state["p"] = MockProvider(script=["ANSWER: The TX-440 has a rating of 400 kilowatts."])
    second = http.post(f"/v1/kb/{kb_id}/ask", json={"question": "And its rating?", "conversation_id": conv}).json()
    assert second["context_from"] == first["message_id"] and second["conversation_id"] == conv
    assert second["effective_question"] == f"And its rating?{PREFIX}{PROCEDURE_Q})"
    assert second["question"] == "And its rating?" and "TX-440" in state["p"].prompts[0]
    # A question that names an entity itself takes no context.
    third = http.post(
        f"/v1/kb/{kb_id}/ask", json={"question": "Which procedure applies to the SG-12?", "conversation_id": conv}
    ).json()
    assert third["context_from"] is None
    # Answers are never context: the first question here names nothing, its answer does.
    state["p"] = MockProvider(script=["ANSWER: MP-101 applies to the TX-440 traction inverter."])
    a = http.post(f"/v1/kb/{kb_id}/ask", json={"question": "Which procedure is the oldest?"}).json()
    b = http.post(f"/v1/kb/{kb_id}/ask", json={"question": "What is it for?", "conversation_id": a["conversation_id"]})
    assert b.json()["context_from"] is None and b.json()["effective_question"] == "What is it for?"
    assert http.get(f"/v1/conversations/{conv}").json()["message_count"] == 3


def test_ask_errors(api):
    http, svc, kb_id, state = api
    other = svc.create_kb("other", "")
    conv = http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q}).json()["conversation_id"]
    res = http.post(f"/v1/kb/{other['id']}/ask", json={"question": "q", "conversation_id": conv})
    assert res.status_code == 409
    assert http.post(f"/v1/kb/{kb_id}/ask", json={"question": "q", "conversation_id": "conv_x"}).status_code == 404
    assert http.post("/v1/kb/kb_missing/ask", json={"question": "q"}).status_code == 404
    assert http.post(f"/v1/kb/{kb_id}/ask", json={"question": ""}).status_code == 422
    assert http.post(f"/v1/kb/{kb_id}/ask", json={"question": "q", "top_k": 99}).status_code == 422
    state["p"] = Failing(providers.ProviderTimeout("slow", "groq"))
    before = http.get("/v1/conversations").json()["total"]
    assert http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q}).status_code == 504
    assert http.get("/v1/conversations").json()["total"] == before  # no empty conversation left behind
    assert http.get(f"/v1/conversations/{conv}").json()["message_count"] == 1


def test_list_rename_delete_and_kb_delete(api):
    http, svc, kb_id, _ = api
    ids = [http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q}).json()["conversation_id"] for _ in range(3)]
    page = http.get("/v1/conversations", params={"kb_id": kb_id, "limit": 2}).json()
    assert page["total"] == 3 and len(page["conversations"]) == 2
    assert page["conversations"][0]["id"] == ids[-1]  # most recently updated first
    res = http.patch(f"/v1/conversations/{ids[0]}", json={"title": "TX-440 questions"})
    assert res.status_code == 200 and res.json()["title"] == "TX-440 questions"
    assert http.patch(f"/v1/conversations/{ids[0]}", json={"title": ""}).status_code == 422
    assert http.patch("/v1/conversations/conv_x", json={"title": "t"}).status_code == 404
    res = http.delete(f"/v1/conversations/{ids[0]}")
    assert res.json() == {"conversation_id": ids[0], "messages_removed": 1}
    assert http.get(f"/v1/conversations/{ids[0]}").status_code == 404
    out = http.delete(f"/v1/knowledge-bases/{kb_id}").json()
    assert out["conversations_removed"] == 2 and out["messages_removed"] == 2
    assert http.get("/v1/conversations").json()["total"] == 0


def events(text):
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n") if not line.startswith(":"))
        if lines:
            out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_streamed_answer(api):
    http, svc, kb_id, state = api
    res = http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q, "stream": True})
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/event-stream")
    got = events(res.text)
    names = [e for e, _ in got]
    assert names[0] == "start" and names[-1] == "answer" and "progress" in names
    progress = [d for e, d in got if e == "progress"]
    assert {"request", "search", "generation", "checks", "citations", "done"} <= {p["event"] for p in progress}
    search = next(p for p in progress if p["event"] == "search")
    assert isinstance(search["retrieved"], int) and search["query"]
    assert "Evidence:" not in res.text and "prompt" not in res.text  # no prompts or evidence text in progress
    answer = got[-1][1]
    assert answer["status"] == "answered" and answer["answer_id"] == got[0][1]["answer_id"]
    stored = http.get(f"/v1/conversations/{answer['conversation_id']}").json()["messages"][0]
    assert stored["id"] == answer["message_id"]

    state["p"] = Failing(providers.RateLimited("slow", "groq"))
    got = events(http.post(f"/v1/kb/{kb_id}/ask", json={"question": PROCEDURE_Q, "stream": True}).text)
    assert got[-1][0] == "error" and got[-1][1]["status"] == 429 and got[-1][1]["code"]
    # validation still fails before the stream starts
    assert http.post("/v1/kb/kb_missing/ask", json={"question": "q", "stream": True}).status_code == 404


def test_ordering_is_stable_within_one_millisecond(api, monkeypatch):
    """Rows written in the same millisecond keep insertion order (newest first where lists are newest first)."""
    from app.storage import repos

    http, svc, kb_id, _ = api
    monkeypatch.setattr(repos, "now", lambda: "2026-12-05T00:00:00.000+00:00")
    names = [f"same-ms-{i}" for i in range(6)]
    for name in names:
        svc.create_kb(name, "")
    listed = [k["name"] for k in svc.repos.kbs.list() if k["name"].startswith("same-ms")]
    assert listed == names
    convs = [svc.repos.conversations.create(kb_id, f"c{i}")["id"] for i in range(6)]
    assert [c["id"] for c in svc.repos.conversations.list(kb_id)["items"]] == convs[::-1]
    for i in range(6):
        svc.repos.conversations.add_message(
            {"conversation_id": convs[0], "kb_id": kb_id, "question": f"q{i}", "effective_question": f"q{i}",
             "answer": "a", "status": "answered", "response": {}}
        )  # fmt: skip
    assert [m["question"] for m in svc.repos.conversations.recent_questions(convs[0])] == [
        f"q{i}" for i in (5, 4, 3, 2, 1)
    ]
    assert [m["question"] for m in svc.repos.conversations.messages(convs[0])["items"]] == [f"q{i}" for i in range(6)]
