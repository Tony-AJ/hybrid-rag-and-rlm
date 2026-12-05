"""Stage 9 regression: the product engine returns the frozen research evidence.

For every query of the Meridian benchmark (60) and of Northvale (44), the hybrid
engine at its defaults must return the same node ids, in the same order, with the
same hops and texts as `rlm.loop.FrozenRetriever` (the Phase 1 frozen config that
every research result used). Skipped when the corpus stores are not present.
"""

import json
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
bench = pytest.importorskip("benchmark")
rlm_loop = pytest.importorskip("rlm.loop")

from app.retrieval.backends import ServiceBackend  # noqa: E402
from app.retrieval.engine import ENGINE, Request  # noqa: E402

CORPORA = {"meridian-transit-v1": 60, "northvale-hospital-v1": 44}


def queries(corpus):
    data = json.loads((ROOT / corpus["dataset"]).read_text(encoding="utf-8"))
    rows = data["queries"] if isinstance(data, dict) else data
    return [row["query"] for row in rows]


def key(rows):
    """(node, hop, from vector, text) per evidence row, for either result shape."""
    return [
        (r["node_id"], r["hop"], r.get("retrieved_by_vector", r.get("origin") == "vector"), r["text"]) for r in rows
    ]


@pytest.mark.parametrize("corpus_id", sorted(CORPORA))
def test_engine_returns_the_frozen_evidence(corpus_id):
    corpus = bench.resolve_corpus(corpus_id)
    if not (ROOT / corpus["vector_db_path"]).exists() or not (ROOT / corpus["graph_db_path"]).exists():
        pytest.skip(f"{corpus_id} stores are not present")
    service = bench.build_service(corpus)
    frozen = rlm_loop.load_frozen_retrieval_config()
    reference = rlm_loop.FrozenRetriever(service, frozen)
    backend = ServiceBackend(service)
    selected = frozen["selected"]

    items = queries(corpus)
    assert len(items) == CORPORA[corpus_id]
    latencies, mismatches = [], []
    for query in items:
        expected = reference.retrieve(query, int(selected["top_k"]))
        started = time.perf_counter()
        result = ENGINE.run(backend, Request(query, exact_ids=False))
        latencies.append((time.perf_counter() - started) * 1000)
        got = result["evidence"]
        assert (
            result["config"]["seed_k"] == selected["seed_k"] and result["config"]["max_depth"] == selected["max_depth"]
        )
        assert (result["config"]["alpha"], result["config"]["beta"], result["config"]["gamma"]) == (
            selected["alpha"],
            selected["beta"],
            selected["gamma"],
        )
        assert not result["truncated"], query
        if key(expected) != key(got):
            mismatches.append(query)
    assert mismatches == []
    latencies.sort()
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    assert p95 < 1000, f"p95 {p95:.1f} ms"
