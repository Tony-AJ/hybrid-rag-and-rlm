"""Stage 9: retrieval engine (fusion equivalence, bounds, KB retrieval, API)."""

import random
from types import SimpleNamespace

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from app.retrieval import backends, fusion
from app.retrieval.backends import KBBackend, ServiceBackend
from app.retrieval.engine import ENGINE, MODES, Request
from tests.test_ingestion import FakeEmbedder
from tests.test_ingestion_e2e import build

# ------------------------------------------------------------ fusion equivalence


class FakeVectorDB:
    def __init__(self, rows):
        self.rows = rows

    def search(self, query, k):
        return self.rows[:k]


class FakeGraphDB:
    def __init__(self, graph):
        self.graph = graph

    def get_node(self, node_id):
        return SimpleNamespace(text=self.graph.nodes[node_id]["text"]) if node_id in self.graph else None


def random_case(rng):
    graph = nx.MultiDiGraph()
    n = rng.randint(3, 40)
    for i in range(n):
        graph.add_node(f"n{i}", text=f"text {i}")
    for _ in range(rng.randint(0, n * 3)):
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b:
            graph.add_edge(f"n{a}", f"n{b}", type=rng.choice(["serves", "maintains"]))
    seeds = rng.sample(range(n), min(n, rng.randint(1, 6)))
    sims = [round(rng.uniform(0.2, 0.9), rng.choice([1, 6])) for _ in seeds]
    rows = [(f"n{i}", f"text {i}", s, {"id": f"n{i}"}) for i, s in zip(seeds, sims, strict=True)]
    return graph, rows


@pytest.mark.parametrize("case", range(300))
def test_fusion_matches_the_frozen_research_scorer(case):
    ablation = pytest.importorskip("experiments.fusion_ablation")
    rng = random.Random(case)
    graph, rows = random_case(rng)
    max_depth = rng.choice([0, 1, 2, 3])
    seed_k, top_k = rng.randint(1, 6), rng.randint(1, 10)
    service = SimpleNamespace(vector_db=FakeVectorDB(rows), graph_db=FakeGraphDB(graph))
    candidates = ablation.collect_candidates(service, "q", seed_k, max_depth)
    expected = ablation.VARIANTS["no_hop0_graph"](candidates, top_k, max_depth)

    backend = ServiceBackend(SimpleNamespace(graph_db=FakeGraphDB(graph)))
    config = fusion.FusionConfig(seed_k=seed_k, top_k=top_k, max_depth=max_depth)
    collection = fusion.collect(rows[:seed_k], backend.successors, backend.node, config)
    ranked = fusion.score(collection, config)[:top_k]
    assert [c.node_id for c in ranked] == expected
    assert {k: (v["hop"], v["retrieved_by_vector"]) for k, v in candidates.items()} == {
        k: (c.hop, c.retrieved_by_vector) for k, c in collection.candidates.items()
    }
    assert collection.truncated == []


def test_score_parts_add_up_and_seeds_get_no_graph_credit():
    graph = nx.MultiDiGraph()
    for i in range(4):
        graph.add_node(f"n{i}", text=str(i))
    graph.add_edge("n0", "n2", type="serves")
    graph.add_edge("n2", "n3", type="serves")
    backend = ServiceBackend(SimpleNamespace(graph_db=FakeGraphDB(graph)))
    rows = [("n0", "0", 0.8, {}), ("n1", "1", 0.4, {})]
    col = fusion.collect(rows, backend.successors, backend.node, fusion.FROZEN)
    by_id = {c.node_id: c for c in fusion.score(col, fusion.FROZEN)}
    assert by_id["n0"].graph_part == 0 and by_id["n0"].score == 0.6
    assert by_id["n2"].hop == 1 and by_id["n2"].score == round(0.4 / 2 - 0.05, 4)
    assert by_id["n3"].hop == 2 and by_id["n3"].reached_from == "n2"
    assert [e.target for e in fusion.path(col, "n3")] == ["n2", "n3"]
    for c in by_id.values():
        assert c.score == round(max(0.0, c.vector_part + c.graph_part - c.penalty), 4)


def test_traversal_is_bounded():
    graph = nx.MultiDiGraph()
    graph.add_node("hub", text="hub")
    for i in range(50):
        graph.add_node(f"x{i}", text="x")
        graph.add_edge("hub", f"x{i}", type="t")
    backend = ServiceBackend(SimpleNamespace(graph_db=FakeGraphDB(graph)))
    rows = [("hub", "hub", 0.9, {})]
    col = fusion.collect(rows, backend.successors, backend.node, fusion.FusionConfig(max_edges_per_node=10))
    assert len(col.candidates) == 11 and col.truncated == ["edge budget reached at hub"]
    col = fusion.collect(rows, backend.successors, backend.node, fusion.FusionConfig(max_nodes=5))
    assert len(col.candidates) == 5 and col.truncated == ["node budget reached"]
    col = fusion.collect(rows, backend.successors, backend.node, fusion.FusionConfig(max_depth=0))
    assert list(col.candidates) == ["hub"] and col.edges == []


def test_request_validation():
    for bad in (
        Request(" "),
        Request("q", mode="keyword"),
        Request("q", top_k=0),
        Request("q", max_depth=9),
        Request("q", max_nodes=0),
    ):
        with pytest.raises(ValueError):
            bad.validate()


# ------------------------------------------------------------ knowledge bases

NETWORK = b"""# Network

## Depots

The North Signal Depot serves Harbour Row Station.

## Stations

Harbour Row Station has twelve platforms and opened in 1998.

## Notices

Timetables change twice a year. Bicycles are allowed outside peak hours.
"""

RATING_A = b"# Inverter sheet A\n\nThe TX-440 inverter rating is 400 kW according to the 2024 sheet.\n"
RATING_B = b"# Inverter sheet B\n\nThe TX-440 inverter rating is 450 kW according to the 2026 sheet.\n"


@pytest.fixture
def kb(tmp_path):
    svc = build(tmp_path, embedder=FakeEmbedder(dim=256))
    kb = svc.create_kb("transit", "")
    docs = {}
    for name, data in (("network.md", NETWORK), ("sheet_a.md", RATING_A), ("sheet_b.md", RATING_B)):
        doc, _job, _dup = svc.upload(name, data, kb["id"])
        docs[name] = doc["id"]
    assert svc.run_pending() == 3
    assert all(svc.document(d)["status"] == "completed" for d in docs.values())
    return svc, kb["id"], docs


def test_multi_hop_reaches_a_chunk_the_query_does_not_describe(kb):
    svc, kb_id, docs = kb
    backend = KBBackend(svc, kb_id)
    out = ENGINE.run(backend, Request("Which station does the North Signal Depot serve?", seed_k=1), debug=True)
    first, *rest = out["evidence"]
    assert first["origin"] == "vector" and "North Signal Depot serves" in first["text"]
    hop = next(e for e in rest if "twelve platforms" in e["text"])
    assert hop["origin"] == "graph" and hop["hop"] == 1 and hop["reached_from"] == first["node_id"]
    (edge,) = hop["path"]
    assert edge["type"] == "serves" and edge["subject"] == "North Signal Depot"
    assert edge["object"] == "Harbour Row Station" and edge["verification"] == "supported"
    assert hop["source"]["document_id"] == docs["network.md"] and hop["source"]["section"].endswith("Stations")
    assert hop["scores"]["graph_part"] == 0.2 and hop["scores"]["vector_part"] == 0
    assert {"relation": "serves"}.items() <= first["relations"][0].items()
    assert out["debug"]["edges"] and out["debug"]["final_ranking"][0] == first["node_id"]
    assert set(out["timings_ms"]) >= {"embed_query", "vector_search", "traverse", "score", "total"}

    # without the graph the second hop is not reachable from one seed
    vec = ENGINE.run(backend, Request("Which station does the North Signal Depot serve?", mode="vector", top_k=1))
    assert [e["origin"] for e in vec["evidence"]] == ["vector"]


def test_graph_mode_seeds_from_query_entities(kb):
    svc, kb_id, _docs = kb
    out = ENGINE.run(KBBackend(svc, kb_id), Request("Tell me about the North Signal Depot", mode="graph"))
    origins = [(e["origin"], e["hop"]) for e in out["evidence"]]
    assert origins[0] == ("entity", 0) and ("graph", 1) in origins
    assert any("twelve platforms" in e["text"] for e in out["evidence"])


def test_no_relevant_result_is_empty_with_a_reason(kb, tmp_path):
    svc, kb_id, _docs = kb
    out = ENGINE.run(KBBackend(svc, kb_id), Request("weather forecast for tomorrow", mode="graph"))
    assert out["evidence"] == [] and "no entity" in out["warnings"][0]

    empty = svc.create_kb("empty", "")
    out = ENGINE.run(KBBackend(svc, empty["id"]), Request("anything at all"))
    assert out["evidence"] == [] and out["counts"]["seeds"] == 0 and "returned nothing" in out["warnings"][0]


def test_conflicting_documents_are_both_returned_with_their_sources(kb):
    svc, kb_id, docs = kb
    out = ENGINE.run(KBBackend(svc, kb_id), Request("What is the TX-440 inverter rating?", top_k=3))
    by_doc = {e["source"]["document_id"]: e for e in out["evidence"]}
    assert docs["sheet_a.md"] in by_doc and docs["sheet_b.md"] in by_doc
    assert "400 kW" in by_doc[docs["sheet_a.md"]]["text"] and "450 kW" in by_doc[docs["sheet_b.md"]]["text"]
    assert by_doc[docs["sheet_a.md"]]["source"]["filename"] == "sheet_a.md"

    only_a = ENGINE.run(KBBackend(svc, kb_id, [docs["sheet_a.md"]]), Request("What is the TX-440 inverter rating?"))
    assert {e["source"]["document_id"] for e in only_a["evidence"]} == {docs["sheet_a.md"]}


def test_exact_ids_are_added_after_the_ranking(kb):
    svc, kb_id, docs = kb
    backend = KBBackend(svc, kb_id)
    out = ENGINE.run(backend, Request("rating TX-440", top_k=1, seed_k=1))
    ranked = [e for e in out["evidence"] if e["rank"] is not None]
    extra = [e for e in out["evidence"] if e["origin"] == "exact_id"]
    assert len(ranked) == 1 and len(extra) == 1 and extra[0]["identifier"] == "TX-440"
    assert ENGINE.ranking(backend, Request("rating TX-440", top_k=1, seed_k=1)) == [ranked[0]["node_id"]]
    off = ENGINE.run(backend, Request("rating TX-440", top_k=1, seed_k=1, exact_ids=False))
    assert [e["origin"] for e in off["evidence"]] == [ranked[0]["origin"]]


def test_unfinished_documents_are_not_searched(kb):
    svc, kb_id, docs = kb
    svc.repos.db.execute("UPDATE documents SET status = 'processing' WHERE id = ?", (docs["sheet_b.md"],))
    out = ENGINE.run(KBBackend(svc, kb_id), Request("What is the TX-440 inverter rating?", top_k=5))
    assert docs["sheet_b.md"] not in {e["source"]["document_id"] for e in out["evidence"]}


def test_verified_only_and_confidence_filter_edges(kb):
    svc, kb_id, _docs = kb
    svc.repos.db.execute("UPDATE relations SET verification = 'unsupported' WHERE relation = 'serves'")
    q = Request("Which station does the North Signal Depot serve?", seed_k=1)
    assert ENGINE.run(KBBackend(svc, kb_id), q)["counts"]["edges_traversed"] >= 1
    assert ENGINE.run(KBBackend(svc, kb_id, verified_only=True), q)["counts"]["edges_traversed"] == 0
    assert ENGINE.run(KBBackend(svc, kb_id, min_confidence=0.9), q)["counts"]["edges_traversed"] == 0


def test_cached_graph_equals_the_per_level_queries(kb, monkeypatch):
    svc, kb_id, _docs = kb
    queries = ["Which station does the North Signal Depot serve?", "TX-440 inverter rating", "Harbour Row Station"]
    backends.clear_graph_cache()
    cached = [ENGINE.run(KBBackend(svc, kb_id), Request(q, mode=m), debug=True) for q in queries for m in MODES]
    assert backends._graph_cache
    monkeypatch.setattr(backends, "GRAPH_CACHE_MAX_RELATIONS", 0)
    backends.clear_graph_cache()
    direct = [ENGINE.run(KBBackend(svc, kb_id), Request(q, mode=m), debug=True) for q in queries for m in MODES]
    assert not backends._graph_cache
    for a, b in zip(cached, direct, strict=True):
        assert a["debug"]["edges"] == b["debug"]["edges"] and a["evidence"] == b["evidence"]


def test_cached_graph_follows_document_changes(kb):
    svc, kb_id, docs = kb
    q = Request("Which station does the North Signal Depot serve?", seed_k=1)
    assert ENGINE.run(KBBackend(svc, kb_id), q)["counts"]["edges_traversed"] >= 1
    svc.delete(docs["network.md"])
    out = ENGINE.run(KBBackend(svc, kb_id), q)
    assert out["counts"]["edges_traversed"] == 0
    assert docs["network.md"] not in {e["source"]["document_id"] for e in out["evidence"]}


def test_ranking_is_stable(kb):
    svc, kb_id, _docs = kb
    backend = KBBackend(svc, kb_id)
    runs = {tuple(ENGINE.ranking(backend, Request("TX-440 inverter depot station"))) for _ in range(5)}
    assert len(runs) == 1


# ------------------------------------------------------------------------ API


@pytest.fixture
def client(kb):
    from app import dependencies
    from app.main import app

    svc, kb_id, docs = kb
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    yield TestClient(app), kb_id, docs
    app.dependency_overrides.pop(dependencies.get_ingestion, None)


def test_api_search_debug_and_errors(client):
    http, kb_id, docs = client
    body = {"query": "Which station does the North Signal Depot serve?", "kb_id": kb_id, "seed_k": 1}
    res = http.post("/retrieval/search", json=body)
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["kb_id"] == kb_id and data["config"]["fusion"] == fusion.FUSION_VERSION and "debug" not in data
    assert any(e["origin"] == "graph" for e in data["evidence"])

    dbg = http.post("/retrieval/debug", json=body).json()
    assert dbg["debug"]["candidates"] and dbg["debug"]["seeds"][0]["vector_rank"] == 1

    res = http.post("/retrieval/search", json={**body, "document_ids": [docs["sheet_a.md"], "nope"]}).json()
    assert "nope" in res["warnings"][-1] and res["filters"]["document_ids"] == [docs["sheet_a.md"]]

    assert http.post("/retrieval/search", json={**body, "kb_id": "missing"}).status_code == 404
    assert http.post("/retrieval/search", json={**body, "mode": "keyword"}).status_code == 422
    assert http.post("/retrieval/search", json={**body, "max_depth": 9}).status_code == 422
    assert http.post("/retrieval/search", json={**body, "query": ""}).status_code == 422
    assert http.post("/retrieval/search", json={"query": "x"}).status_code == 404  # no default KB yet
    cfg = http.get("/retrieval/config").json()
    assert cfg["default"]["alpha"] == 0.6 and cfg["default"]["max_depth"] == 2
