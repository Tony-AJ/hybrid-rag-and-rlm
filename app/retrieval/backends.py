"""Stores the retrieval engine reads from.

- `KBBackend`: a knowledge base built by ingestion (Stage 8). Vector search is the
  KB's Chroma collection; the graph is projected onto chunks: chunk A has an edge
  to chunk B when A states a relation `subject -[type]-> object` and B mentions the
  object. Direction is the relation's, and every edge keeps the relation, its
  evidence sentence, confidence and verification.
- `ServiceBackend`: the node/edge store behind `/search` (`app.service`), which is
  where the research corpora live. Used for the Meridian regression check.

Both return similarity = 1 - L2^2 / 2 (cosine for unit vectors), as `app.vector_db` does.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.retrieval.fusion import Edge

VectorHit = Tuple[str, str, float, Dict[str, Any]]


# Chunk graph per KB, in memory: (kb, filters, document versions) -> {source: [(target, type, relation_id, doc)]}.
# A new, re-ingested or deleted document changes the key, so a stale graph is never used.
GRAPH_CACHE_SIZE = 16
GRAPH_CACHE_MAX_RELATIONS = 200_000
_graph_cache: "OrderedDict[tuple, Dict[str, List[tuple]]]" = OrderedDict()
_graph_lock = threading.Lock()


def clear_graph_cache() -> None:
    with _graph_lock:
        _graph_cache.clear()


def similarity(distance: float) -> float:
    return max(0.0, 1.0 - (distance / 2.0))


class KBBackend:
    kind = "knowledge_base"

    def __init__(
        self,
        ingestion: Any,
        kb_id: str,
        document_ids: Optional[Sequence[str]] = None,
        verified_only: bool = False,
        min_confidence: float = 0.5,
    ):
        self.ingestion = ingestion
        self.db = ingestion.repos.db
        self.kb_id = kb_id
        self.verified_only = verified_only
        self.min_confidence = min_confidence
        rows = self.db.query(
            "SELECT id, updated_at FROM documents WHERE kb_id = ? AND status = 'completed' ORDER BY id", (kb_id,)
        )
        completed = [r["id"] for r in rows]
        self._versions = tuple((r["id"], r["updated_at"]) for r in rows)
        if document_ids is not None:
            wanted = set(document_ids)
            completed = [d for d in completed if d in wanted]
        # Only finished documents are searchable: a document being re-processed is not half-visible.
        self.document_ids: List[str] = completed
        self._allowed = set(completed)
        self.filtered = document_ids is not None

    # ------------------------------------------------------------ vector
    def embed(self, query: str) -> List[float]:
        embedder = self.ingestion.embedder
        if hasattr(embedder, "embed_query"):
            return embedder.embed_query(query)
        return embedder.embed([query])[0]

    def vector(self, embedding: List[float], k: int) -> List[VectorHit]:
        if not self.document_ids:
            return []
        if len(self.document_ids) == 1:
            where: Dict[str, Any] = {"document_id": self.document_ids[0]}
        else:
            where = {"document_id": {"$in": self.document_ids}}
        rows = self.ingestion.vectors.search(self.kb_id, self.ingestion.embedder, embedding, k, where)
        return [(r["id"], r["text"], similarity(r["distance"]), r["metadata"] or {}) for r in rows]

    # ------------------------------------------------------------- graph
    def _edge_filter(self) -> Tuple[str, List[Any]]:
        sql, params = " AND r.confidence >= ?", [self.min_confidence]
        if self.verified_only:
            sql += " AND r.verification = 'supported'"
        return sql, params

    def successors(self, node_id: str, limit: int) -> List[Edge]:
        return self.successors_many([node_id], limit).get(node_id, [])

    def _graph(self) -> Optional[Dict[str, List[tuple]]]:
        """The KB's whole chunk graph, built once per document-version set; None when too large."""
        key = (self.kb_id, self.verified_only, self.min_confidence, self._versions)
        with _graph_lock:
            if key in _graph_cache:
                _graph_cache.move_to_end(key)
                return _graph_cache[key]
        if not self._versions:
            return {}
        count = self.db.one("SELECT COUNT(*) AS n FROM relations WHERE kb_id = ?", (self.kb_id,))["n"]
        if count > GRAPH_CACHE_MAX_RELATIONS:
            return None
        extra, params = self._edge_filter()
        complete = [d for d, _ in self._versions]
        graph: Dict[str, List[tuple]] = {}
        seen = set()
        for start in range(0, len(complete), 500):
            part = complete[start : start + 500]
            marks = ",".join("?" * len(part))
            for source, target, relation, relation_id, target_document in self.db.query(
                "SELECT r.chunk_id, m.chunk_id, r.relation, r.id, m.document_id"
                " FROM relations r JOIN entities o ON o.id = r.object_id"
                " JOIN mentions m ON m.entity_id = r.object_id JOIN chunks c ON c.id = m.chunk_id"
                f" WHERE r.kb_id = ? AND r.document_id IN ({marks}) AND m.chunk_id <> r.chunk_id{extra}"
                " ORDER BY r.chunk_id, r.relation, o.normalized, m.document_id, c.ordinal",
                (self.kb_id, *part, *params),
            ):
                if (source, target) not in seen:
                    seen.add((source, target))
                    graph.setdefault(source, []).append((target, relation, relation_id, target_document))
        with _graph_lock:
            _graph_cache[key] = graph
            while len(_graph_cache) > GRAPH_CACHE_SIZE:
                _graph_cache.popitem(last=False)
        return graph

    def successors_many(self, node_ids: List[str], limit: int) -> Dict[str, List[Edge]]:
        """Outgoing edges of several chunks; per chunk a stable order (relation, object, document, chunk)."""
        out: Dict[str, List[Edge]] = {n: [] for n in node_ids}
        if not node_ids:
            return out
        graph = self._graph()
        if graph is not None:
            for n in node_ids:
                edges = out[n]
                for target, relation, relation_id, target_document in graph.get(n, ()):
                    if target_document in self._allowed:
                        edges.append(Edge(n, target, relation, {"relation_id": relation_id}))
                        if len(edges) >= limit:
                            break
            return out
        extra, params = self._edge_filter()
        marks = ",".join("?" * len(node_ids))
        # Light rows only; the edges the walk keeps are described afterwards (`describe`).
        rows = self.db.query(
            "SELECT r.chunk_id AS source, m.chunk_id AS target, r.relation, r.id AS relation_id,"
            " m.document_id AS target_document"
            " FROM relations r JOIN entities o ON o.id = r.object_id"
            " JOIN mentions m ON m.entity_id = r.object_id JOIN chunks c ON c.id = m.chunk_id"
            f" WHERE r.chunk_id IN ({marks}) AND m.chunk_id <> r.chunk_id{extra}"
            " ORDER BY r.chunk_id, r.relation, o.normalized, m.document_id, c.ordinal",
            (*node_ids, *params),
        )
        seen = set()
        for source, target, relation, relation_id, target_document in rows:
            edges = out[source]
            if len(edges) >= limit or target_document not in self._allowed or (source, target) in seen:
                continue
            seen.add((source, target))
            edges.append(Edge(source, target, relation, {"relation_id": relation_id}))
        return out

    def describe(self, edges: List[Edge]) -> None:
        """Add subject, object, evidence, confidence and verification to edges, in one query."""
        ids = sorted({e.detail["relation_id"] for e in edges if "relation_id" in e.detail})
        if not ids:
            return
        found: Dict[str, Dict[str, Any]] = {}
        for start in range(0, len(ids), 500):
            part = ids[start : start + 500]
            marks = ",".join("?" * len(part))
            for r in self.db.query(
                "SELECT r.id, s.name AS subject, o.name AS object, r.evidence, r.confidence, r.verification"
                " FROM relations r JOIN entities s ON s.id = r.subject_id JOIN entities o ON o.id = r.object_id"
                f" WHERE r.id IN ({marks})",
                tuple(part),
            ):
                found[r["id"]] = {k: r[k] for k in ("subject", "object", "evidence", "confidence", "verification")}
        for e in edges:
            e.detail.update(found.get(e.detail.get("relation_id"), {}))

    def nodes_many(self, node_ids: List[str]) -> Dict[str, Tuple[Optional[str], Optional[Dict[str, Any]]]]:
        if not node_ids:
            return {}
        marks = ",".join("?" * len(node_ids))
        rows = self.db.query(f"SELECT * FROM chunks WHERE id IN ({marks})", tuple(node_ids))
        found = {r["id"]: (r["text"], self._source(dict(r))) for r in rows}
        return {n: found.get(n, (None, None)) for n in node_ids}

    def node(self, node_id: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        row = self.db.one("SELECT * FROM chunks WHERE id = ?", (node_id,))
        if row is None:
            return None, None
        return row["text"], self._source(dict(row))

    def _source(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        return {k: chunk.get(k) for k in ("document_id", "ordinal", "page", "section", "kind")}

    def sources(self, node_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        if not node_ids:
            return {}
        marks = ",".join("?" * len(node_ids))
        rows = self.db.query(
            "SELECT c.id, c.document_id, c.ordinal, c.page, c.section, c.kind, c.char_start, c.char_end,"
            " d.filename, d.title FROM chunks c JOIN documents d ON d.id = c.document_id"
            f" WHERE c.id IN ({marks})",
            tuple(node_ids),
        )
        return {r["id"]: {k: v for k, v in dict(r).items() if k != "id"} for r in rows}

    def relations(self, node_id: str) -> List[Dict[str, Any]]:
        rels = self.ingestion.repos.graph.relations_for_chunk(node_id)
        if self.verified_only:
            rels = [r for r in rels if r["verification"] == "supported"]
        return [r for r in rels if r["confidence"] >= self.min_confidence]

    # ---------------------------------------------------- entity seeds
    def entity_seeds(self, query: str, k: int) -> List[Tuple[str, str, List[str]]]:
        """Chunks mentioning entities named in the query: (chunk_id, text, matched names).

        Identifiers (TX-440, 2026/01) match exactly; names match as whole words of
        the normalised query. Chunks mentioning more of the query's entities come
        first, then document and chunk order.
        """
        from app.ingestion import extraction

        normal = extraction.normalise(query)
        names: Dict[str, str] = {}
        for pattern in (extraction.IDENTIFIER, extraction.REFERENCE):
            for match in pattern.finditer(query):
                names[extraction.normalise(match.group(1))] = match.group(1)
        rows = self.db.query(
            "SELECT DISTINCT normalized, name, type FROM entities WHERE kb_id = ? AND type <> 'identifier'",
            (self.kb_id,),
        )
        for r in rows:
            if len(r["normalized"]) >= 3 and re.search(rf"(?<!\w){re.escape(r['normalized'])}(?!\w)", normal):
                names.setdefault(r["normalized"], r["name"])
        if not names or not self.document_ids:
            return []
        marks = ",".join("?" * len(names))
        rows = self.db.query(
            "SELECT c.id, c.text, c.document_id, c.ordinal, e.name FROM entities e"
            " JOIN mentions m ON m.entity_id = e.id JOIN chunks c ON c.id = m.chunk_id"
            f" WHERE e.kb_id = ? AND e.normalized IN ({marks})",
            (self.kb_id, *names),
        )
        grouped: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            if r["document_id"] not in self._allowed:
                continue
            g = grouped.setdefault(
                r["id"], {"text": r["text"], "key": (r["document_id"], r["ordinal"]), "names": set()}
            )
            g["names"].add(r["name"])
        ordered = sorted(grouped.items(), key=lambda kv: (-len(kv[1]["names"]), kv[1]["key"]))
        return [(cid, g["text"], sorted(g["names"])) for cid, g in ordered[:k]]

    def exact_ids(self, query: str, k: int) -> List[Tuple[str, str, str]]:
        """Chunks stating an identifier written in the query: (chunk_id, text, identifier)."""
        from app.ingestion import extraction

        out: List[Tuple[str, str, str]] = []
        seen = set()
        for pattern in (extraction.IDENTIFIER, extraction.REFERENCE):
            for match in pattern.finditer(query):
                for hit in self.ingestion.lookup(self.kb_id, match.group(1)):
                    if hit["document_id"] in self._allowed and hit["id"] not in seen:
                        seen.add(hit["id"])
                        out.append((hit["id"], hit["text"], match.group(1)))
        return out[:k]


class ServiceBackend:
    """The node/edge store of `app.service.HybridRetrievalService` (no KB, no entity index)."""

    kind = "node_store"

    def __init__(self, service: Any):
        self.service = service
        self.graph = service.graph_db.graph

    def embed(self, query: str) -> List[float]:
        return self.service.vector_db.embedding_function.embed_query(query)

    def vector(self, embedding: List[float], k: int) -> List[VectorHit]:
        results = self.service.vector_db.db.similarity_search_by_vector_with_relevance_scores(embedding, k=k)
        out: List[VectorHit] = []
        for doc, distance in results:
            node_id = doc.metadata.get("id")
            if node_id:
                out.append((str(node_id), doc.page_content, similarity(distance), dict(doc.metadata)))
        return out

    def successors(self, node_id: str, limit: int) -> List[Edge]:
        if node_id not in self.graph:
            return []
        out: List[Edge] = []
        for target in self.graph.successors(node_id):
            data = next(iter(self.graph[node_id][target].values()), {})
            out.append(Edge(node_id, str(target), str(data.get("type", "related_to")), {"weight": data.get("weight")}))
            if len(out) >= limit:
                break
        return out

    def node(self, node_id: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        node = self.service.graph_db.get_node(node_id)
        if node is None:
            return None, None
        return node.text, dict(getattr(node, "metadata", None) or {})

    def sources(self, node_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        out = {}
        for node_id in node_ids:
            if node_id in self.graph:
                meta = dict(self.graph.nodes[node_id].get("metadata") or {})
                out[node_id] = {"metadata": meta}
        return out

    def relations(self, node_id: str) -> List[Dict[str, Any]]:
        if node_id not in self.graph:
            return []
        return [
            {"relation": str(data.get("type", "related_to")), "subject": node_id, "object": str(target)}
            for _, target, data in sorted(
                self.graph.out_edges(node_id, data=True), key=lambda e: (str(e[2].get("type")), str(e[1]))
            )
        ]

    def entity_seeds(self, query: str, k: int) -> List[Tuple[str, str, List[str]]]:
        return []

    def exact_ids(self, query: str, k: int) -> List[Tuple[str, str, str]]:
        return []
