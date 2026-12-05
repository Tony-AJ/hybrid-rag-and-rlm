"""Tests for app.answer_checks: VERIFIER_ENABLED checks and the LLM_TIMEOUT_S guard. No vector store needed."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest

from app import answer_checks as ac

ROOT = Path(__file__).resolve().parents[1]


class FakeProvider:
    EVALUATIVE = False
    config = SimpleNamespace(provider="fake", model="fake-1")

    def __init__(self, delay=0.0):
        self.delay = delay

    def generate(self, prompt):
        time.sleep(self.delay)
        return f"echo {len(prompt)}"


def test_guard_records_prompts_and_returns():
    guard = ac.GuardedProvider(FakeProvider(), timeout_s=2)
    assert guard.generate("hello") == "echo 5"
    assert guard.prompts == ["hello"]


def test_guard_times_out():
    guard = ac.GuardedProvider(FakeProvider(delay=1.0), timeout_s=0.05)
    with pytest.raises(ac.LLMTimeout):
        guard.generate("slow")


# ------------------------------ checks on the Meridian graph ----------------


@pytest.fixture(scope="module")
def meridian():
    data = json.loads((ROOT / "benchmark_corpora/meridian/corpus_graph.json").read_text(encoding="utf-8"))
    graph = nx.MultiDiGraph()
    for node in data["nodes"]:
        graph.add_node(node["id"], text=node["text"], metadata=node.get("metadata") or {})
    for edge in data["edges"]:
        graph.add_edge(edge["source"], edge["target"], type=edge["type"])

    class Retriever:
        def fetch(self, node):
            return {"node_id": node, "text": graph.nodes[node]["text"]} if node in graph else None

        def relations(self, node):
            out = {}
            for _, target, d in graph.out_edges(node, data=True):
                out.setdefault(d["type"], []).append(target)
            return out

    service = SimpleNamespace(graph_db=SimpleNamespace(graph=graph))
    return service, Retriever(), graph


def prompt(graph, *nodes):
    lines = [f"[{i}] ({n}) {graph.nodes[n]['text']}" for i, n in enumerate(nodes, 1)]
    return "Question: q\nEvidence:\n" + "\n".join(lines) + "\nAnswer:"


def test_disabled_and_unknown_corpus_are_reported(meridian):
    service, retriever, _ = meridian
    off = ac.apply(False, "meridian-transit-v1", service, retriever, "MP-101.", "q", [])
    assert off == {"final_answer": "MP-101.", "checks": {"applied": False, "reason": "VERIFIER_ENABLED=false"}}
    other = ac.apply(True, "romeo-and-juliet-summary-v1", service, retriever, "x", "q", [])
    assert other["checks"]["applied"] is False and other["final_answer"] == "x"


def test_gate_abstains_on_unreceived_entity(meridian):
    service, retriever, graph = meridian
    out = ac.apply(
        True,
        "meridian-transit-v1",
        service,
        retriever,
        "Trains were held at Alder Vale.",
        "Where were trains held in incident 2026/01?",
        [prompt(graph, "equipment_PD-90")],
    )
    assert out["checks"]["gate"]["decision"] == "abstain"
    assert out["final_answer"] == ac.ea.ABSTAIN_ANSWER


def test_ambiguity_enumerates_on_real_graph(meridian):
    service, retriever, graph = meridian
    procs = sorted(t for t in retriever.relations("equipment_TX-440").get("maintained_by", []))
    assert len(procs) >= 2
    first = procs[0].split("_", 1)[1]
    out = ac.apply(
        True,
        "meridian-transit-v1",
        service,
        retriever,
        f"{first} maintains it.",
        "Which maintenance procedure maintains the TX-440?",
        [prompt(graph, "equipment_TX-440", *procs)],
    )
    assert out["checks"]["ambiguity"]["decision"] == "enumerate"
    assert out["final_answer"].startswith("More than one procedure")
    assert out["checks"]["changed"] is True


def test_supported_answer_passes_unchanged(meridian):
    service, retriever, graph = meridian
    procs = sorted(retriever.relations("equipment_TX-440")["maintained_by"])
    answer = " and ".join(p.split("_", 1)[1] for p in procs) + "."
    out = ac.apply(
        True,
        "meridian-transit-v1",
        service,
        retriever,
        answer,
        "Which maintenance procedures maintain the TX-440?",
        [prompt(graph, "equipment_TX-440", *procs)],
    )
    assert out["final_answer"] == answer
    assert out["checks"]["changed"] is False and out["checks"]["latency_ms"] < 1000
