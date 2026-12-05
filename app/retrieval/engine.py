"""Retrieval engine (Stage 9): vector, graph and hybrid retrieval with traceable evidence.

- `vector`: top-k chunks by similarity.
- `graph`: seeds are the chunks that mention entities named in the query (exact
  identifiers, whole-word names); bounded BFS along relation direction;
  graph_score = 1/(1+hop).
- `hybrid` (default): the frozen Phase 1 fusion `no_hop0_graph` over vector seeds
  and the bounded BFS (`app.retrieval.fusion`).

Exact identifiers: with `exact_ids` (default on) a chunk stating an identifier that
is written in the query (TX-440, 2026/01) is added after the ranked evidence with
origin `exact_id` when the ranking did not already return it. The ranked part is
never reordered by this, so the frozen fusion stays as it was measured (R7/R8 idx).

Every evidence item says where it came from: origin, vector rank and similarity,
hop and the edge path from its seed, the score parts, the source (document, page,
section) and the chunk's typed relations. Every step is timed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Dict, List

from app.retrieval import fusion
from app.retrieval.fusion import Candidate, Collection, Edge, FusionConfig

MODES = ("vector", "graph", "hybrid")
MAX_TOP_K = 50
MAX_DEPTH = 3


@dataclass
class Request:
    query: str
    mode: str = "hybrid"
    top_k: int = fusion.FROZEN.top_k
    seed_k: int = fusion.FROZEN.seed_k
    max_depth: int = fusion.FROZEN.max_depth
    max_nodes: int = fusion.FROZEN.max_nodes
    max_edges_per_node: int = fusion.FROZEN.max_edges_per_node
    exact_ids: bool = True

    def config(self) -> FusionConfig:
        return replace(
            fusion.FROZEN,
            top_k=self.top_k,
            seed_k=self.seed_k,
            max_depth=self.max_depth,
            max_nodes=self.max_nodes,
            max_edges_per_node=self.max_edges_per_node,
        )

    def validate(self) -> None:
        if not self.query or not self.query.strip():
            raise ValueError("query is empty")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not 1 <= self.top_k <= MAX_TOP_K or not 1 <= self.seed_k <= MAX_TOP_K:
            raise ValueError(f"top_k and seed_k must be in [1, {MAX_TOP_K}]")
        if not 0 <= self.max_depth <= MAX_DEPTH:
            raise ValueError(f"max_depth must be in [0, {MAX_DEPTH}]")
        if self.max_nodes < 1 or self.max_edges_per_node < 1:
            raise ValueError("max_nodes and max_edges_per_node must be positive")


class Timer:
    def __init__(self) -> None:
        self.ms: Dict[str, float] = {}
        self._start = time.perf_counter()

    def step(self, name: str, fn):
        started = time.perf_counter()
        try:
            return fn()
        finally:
            self.ms[name] = round((time.perf_counter() - started) * 1000, 3)

    def total(self) -> Dict[str, float]:
        return {**self.ms, "total": round((time.perf_counter() - self._start) * 1000, 3)}


def _edge(e: Edge) -> Dict[str, Any]:
    return {"source": e.source, "target": e.target, "type": e.type, **e.detail}


def _candidate(c: Candidate, mode: str) -> Dict[str, Any]:
    return {
        "node_id": c.node_id,
        "origin": c.origin if mode != "graph" or c.hop > 0 else "entity",
        "vector_rank": c.vector_rank,
        "similarity": None if c.similarity is None else round(c.similarity, 6),
        "hop": c.hop,
        "reached_from": c.reached_from,
        "scores": {
            "vector_norm": None if c.norm is None else round(c.norm, 6),
            "vector_part": round(c.vector_part, 6),
            "graph_score": round(c.graph_score, 6),
            "graph_part": round(c.graph_part, 6),
            "penalty": round(c.penalty, 6),
            "final": c.score,
        },
    }


class RetrievalEngine:
    def run(self, backend: Any, request: Request, debug: bool = False) -> Dict[str, Any]:
        request.validate()
        config = request.config()
        timer = Timer()
        warnings: List[str] = []
        seeds_info: List[Dict[str, Any]] = []

        if request.mode == "graph":
            hits = timer.step("entity_seeds", lambda: backend.entity_seeds(request.query, config.seed_k))
            seeds = [(cid, text, None, {}) for cid, text, _names in hits]
            seeds_info = [{"node_id": cid, "entities": names} for cid, _text, names in hits]
            if not hits:
                warnings.append("no entity of the query was found in the knowledge base")
        else:
            embedding = timer.step("embed_query", lambda: backend.embed(request.query))
            k = config.top_k if request.mode == "vector" else config.seed_k
            seeds = timer.step("vector_search", lambda: backend.vector(embedding, k))
            seeds_info = [
                {"node_id": s[0], "vector_rank": i, "similarity": round(s[2], 6)} for i, s in enumerate(seeds, 1)
            ]
            if not seeds:
                warnings.append("the vector search returned nothing (empty knowledge base or filter)")

        if request.mode == "vector":
            collection = Collection(
                {s[0]: Candidate(s[0], s[1], True, i, s[2], metadata=s[3]) for i, s in enumerate(seeds, 1)},
                [s[0] for s in seeds],
                [],
                [],
            )
            ranked = timer.step("score", lambda: self._vector_rank(collection))
        else:
            collection = timer.step(
                "traverse",
                lambda: fusion.collect(
                    seeds,
                    backend.successors,
                    backend.node,
                    config,
                    getattr(backend, "successors_many", None),
                    getattr(backend, "nodes_many", None),
                ),
            )
            ranked = timer.step("score", lambda: fusion.score(collection, config))
            if hasattr(backend, "describe"):
                timer.step("describe_edges", lambda: backend.describe(collection.edges))
        top = ranked[: config.top_k]

        extra: List[Dict[str, Any]] = []
        if request.exact_ids:
            hits = timer.step("exact_ids", lambda: backend.exact_ids(request.query, MAX_TOP_K))
            chosen = {c.node_id for c in top}
            extra = [
                {"node_id": cid, "text": text, "identifier": ident} for cid, text, ident in hits if cid not in chosen
            ][: config.top_k]

        ids = [c.node_id for c in top] + [e["node_id"] for e in extra]
        sources = timer.step("sources", lambda: backend.sources(ids))
        relations = timer.step("relations", lambda: {i: backend.relations(i) for i in ids})

        evidence = []
        for rank, c in enumerate(top, 1):
            item = _candidate(c, request.mode)
            item.update(
                rank=rank,
                score=c.score,
                text=c.text,
                path=[_edge(e) for e in fusion.path(collection, c.node_id)],
                source=sources.get(c.node_id),
                relations=relations.get(c.node_id, []),
            )
            evidence.append(item)
        for e in extra:
            evidence.append(
                {
                    "node_id": e["node_id"],
                    "origin": "exact_id",
                    "identifier": e["identifier"],
                    "rank": None,
                    "score": None,
                    "text": e["text"],
                    "hop": None,
                    "path": [],
                    "source": sources.get(e["node_id"]),
                    "relations": relations.get(e["node_id"], []),
                }
            )

        if collection.truncated:
            warnings.extend(collection.truncated)
        out: Dict[str, Any] = {
            "query": request.query,
            "mode": request.mode,
            "backend": backend.kind,
            "config": {**config.as_dict(), "exact_ids": request.exact_ids},
            "evidence": evidence,
            "truncated": bool(collection.truncated),
            "warnings": warnings,
            "counts": {
                "seeds": len(collection.seeds),
                "candidates": len(collection.candidates),
                "edges_traversed": len(collection.edges),
                "evidence": len(evidence),
            },
        }
        if debug:
            out["debug"] = {
                "seeds": seeds_info,
                "edges": [_edge(e) for e in collection.edges],
                "candidates": [{**_candidate(c, request.mode), "text": c.text[:200]} for c in ranked],
                "final_ranking": [c.node_id for c in top],
            }
        out["timings_ms"] = timer.total()
        return out

    @staticmethod
    def _vector_rank(collection: Collection) -> List[Candidate]:
        for c in collection.candidates.values():
            c.score = round(c.similarity or 0.0, 4)
            c.vector_part = c.similarity or 0.0
        return list(collection.candidates.values())

    def ranking(self, backend: Any, request: Request) -> List[str]:
        """Only the ranked node ids (no exact-id additions), for regression checks."""
        result = self.run(backend, replace(request, exact_ids=False))
        return [e["node_id"] for e in result["evidence"]]


ENGINE = RetrievalEngine()
