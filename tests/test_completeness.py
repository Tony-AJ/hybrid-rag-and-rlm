"""Unit tests for rlm.completeness (cc-1.0). Fake provider and retriever; no stores, no model."""

from rlm import completeness as cc
from rlm.providers import GenerationResult


class FakeProvider:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return GenerationResult(text=self.replies.pop(0), model="fake", provider="fake",
                                input_tokens=100, output_tokens=10, latency_ms=1.0)


class FakeRetriever:
    def __init__(self, ranking):
        self.ranking = ranking
        self.queries = []

    def retrieve(self, query, top_k):
        self.queries.append(query)
        return [{"node_id": n, "text": f"text {n}", "relations": {}} for n in self.ranking[:top_k]]


EVIDENCE = [{"node_id": "procedure_MP-101", "text": "MP-101 applies to TX-440.", "relations": {}}]


def test_complete_keeps_draft_with_one_call():
    provider = FakeProvider(["COMPLETE"])
    trace = cc.completeness_check(FakeRetriever([]), provider, "q", "MP-101", EVIDENCE)
    assert trace["decision"] == "complete" and trace["final_answer"] == "MP-101"
    assert trace["generation_calls"] == 1 and trace["retrieval_calls"] == 0
    assert "Draft answer: MP-101" in provider.prompts[0]


def test_search_adds_chunks_and_reanswers():
    provider = FakeProvider(["SEARCH: all procedures for TX-440", "ANSWER: MP-101 and MP-102"])
    retriever = FakeRetriever(["procedure_MP-101", "procedure_MP-102"])
    trace = cc.completeness_check(retriever, provider, "q", "MP-101", EVIDENCE)
    assert retriever.queries == ["all procedures for TX-440"]
    assert trace["added"] == ["procedure_MP-102"]
    assert trace["final_answer"] == "MP-101 and MP-102" and trace["answer_changed"]
    assert trace["generation_calls"] == 2 and trace["input_tokens"] == 200
    assert "(procedure_MP-102)" in provider.prompts[1]


def test_search_with_nothing_new_keeps_draft():
    provider = FakeProvider(["SEARCH: more"])
    trace = cc.completeness_check(FakeRetriever(["procedure_MP-101"]), provider, "q", "MP-101", EVIDENCE)
    assert trace["final_answer"] == "MP-101" and trace["generation_calls"] == 1 and trace["added"] == []


def test_unparsed_reply_keeps_draft():
    trace = cc.completeness_check(FakeRetriever([]), FakeProvider(["Looks fine."]), "q", "MP-101", EVIDENCE)
    assert trace["decision"] == "unparsed" and trace["final_answer"] == "MP-101"
