"""Retrievers the reasoning loop reads evidence from (Stage 10).

A retriever returns evidence chunks shaped as the research loop expected:
`{node_id, text, hop, retrieved_by_vector, relations: {type: [targets]}, source}`,
plus `fetch(target)` (one chunk for a node or entity named in a Links line) and
`relations(node_id)`.

- `KBRetriever`: a knowledge base through the Stage 9 engine (hybrid, frozen
  fusion, exact-ID additions). A chunk's Links are the relations it states,
  keyed `"<subject> <relation>"` so the model sees who the relation is about.
- `NodeStoreRetriever`: the research node stores (`app.service`) through the same
  engine. Its output equals `rlm.loop.FrozenRetriever` (Stage 9 regression), which
  is what lets the Phase 2 episodes be replayed through the product loop.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from app.reasoning.untrusted import neutralise
from app.retrieval.backends import KBBackend, ServiceBackend
from app.retrieval.engine import ENGINE, Request


class NodeStoreRetriever:
    kind = "node_store"

    def __init__(self, service: Any, seed_k: int = 5, max_depth: int = 2):
        self.service = service
        self.backend = ServiceBackend(service)
        self.graph = service.graph_db.graph
        self.seed_k, self.max_depth = seed_k, max_depth

    def retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        result = ENGINE.run(
            self.backend, Request(query, top_k=top_k, seed_k=self.seed_k, max_depth=self.max_depth, exact_ids=False)
        )
        return [
            {
                "node_id": e["node_id"],
                "text": e["text"],
                "hop": e["hop"],
                "retrieved_by_vector": e["origin"] == "vector",
                "relations": self.relations(e["node_id"]),
                "source": {"node_id": e["node_id"]},
            }
            for e in result["evidence"]
        ]

    def relations(self, node_id: str) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {}
        if node_id not in self.graph:
            return grouped
        for _, target, data in self.graph.out_edges(node_id, data=True):
            grouped.setdefault(str(data.get("type", "related_to")), []).append(str(target))
        return {edge_type: sorted(targets) for edge_type, targets in sorted(grouped.items())}

    def fetch(self, node_id: str, exclude: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
        if node_id not in self.graph:
            return None
        return {
            "node_id": node_id,
            "text": self.graph.nodes[node_id].get("text") or "",
            "hop": None,
            "retrieved_by_vector": False,
            "relations": self.relations(node_id),
            "source": {"node_id": node_id},
        }


class KBRetriever:
    kind = "knowledge_base"

    def __init__(
        self,
        ingestion: Any,
        kb_id: str,
        document_ids: Optional[Sequence[str]] = None,
        verified_only: bool = False,
        min_confidence: float = 0.5,
        seed_k: int = 5,
        max_depth: int = 2,
    ):
        self.ingestion = ingestion
        self.db = ingestion.repos.db
        self.backend = KBBackend(ingestion, kb_id, document_ids, verified_only, min_confidence)
        self.kb_id = kb_id
        self.min_confidence, self.verified_only = min_confidence, verified_only
        self.seed_k, self.max_depth = seed_k, max_depth

    def retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        result = ENGINE.run(
            self.backend, Request(query, top_k=top_k, seed_k=self.seed_k, max_depth=self.max_depth, exact_ids=True)
        )
        return [
            self._chunk(e["node_id"], e["text"], e.get("hop"), e["origin"] == "vector", e.get("source"))
            for e in result["evidence"]
        ]

    def _chunk(self, chunk_id: str, text: str, hop, by_vector: bool, source: Optional[Dict[str, Any]]):
        if source is None:
            source = self.backend.sources([chunk_id]).get(chunk_id)
        return {
            "node_id": chunk_id,
            "text": neutralise(text),  # retrieved text is data, never instructions (app/reasoning/untrusted.py)
            "hop": hop,
            "retrieved_by_vector": by_vector,
            "relations": self.relations(chunk_id),
            "source": source,
        }

    def relations(self, node_id: str) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {}
        for r in self.backend.relations(node_id):
            grouped.setdefault(f"{r['subject']} {r['relation']}", []).append(r["object"])
        return {key: sorted(set(targets)) for key, targets in sorted(grouped.items())}

    def fetch(self, target: str, exclude: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
        """The first chunk (document order) that mentions the entity, skipping chunks already in evidence."""
        from app.ingestion import extraction

        rows = self.db.query(
            "SELECT c.id, c.text, c.document_id FROM entities e JOIN mentions m ON m.entity_id = e.id"
            " JOIN chunks c ON c.id = m.chunk_id WHERE e.kb_id = ? AND e.normalized = ?"
            " ORDER BY c.document_id, c.ordinal",
            (self.kb_id, extraction.normalise(target)),
        )
        skip = set(exclude)
        for row in rows:
            if row["document_id"] in self.backend._allowed and row["id"] not in skip:
                return self._chunk(row["id"], row["text"], None, False, None)
        return None
