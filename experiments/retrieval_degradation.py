"""Retrieval-time degradation for robustness experiment R3 (PREREGISTRATION_R3.md).

`DegradedRetriever` wraps any retriever adapter with the FrozenRetriever
interface (retrieve / fetch / relations / as_record) and changes only what
retrieve() returns. The corpus, graph, vector store and node text are never
modified, and nothing is written to disk.

Unlike R1's MaskedRetriever, a hidden node is *not* unavailable: fetch() still
returns its text. The node exists; the retriever just fails to surface it.

Spec fields (all optional; an empty spec passes every call through unchanged):

  hide             node ids dropped from retrieve() rankings
  hide_scope       "question": hidden only when the retrieval query is the
                   original question (case- and whitespace-insensitive), so a
                   reformulated SEARCH query is ranked normally;
                   "all": hidden on every retrieve() call
  question         the original question, required when hide_scope is "question"
  inject           [{"node_id": ..., "rank": 1}] nodes inserted into every
                   retrieve() ranking at a 1-based rank (a similar but wrong
                   chunk); the list is then cut back to top_k
  strip_relations  true: chunks returned by retrieve() and fetch() carry no
                   graph relations, so no `Links:` line reaches the model.
                   relations() itself is unchanged (the graph still exists;
                   only the chunk metadata shown to the model is lost)
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

DEGRADATION_VERSION = "degrade-1.0"
SCOPES = ("question", "all")


def normalise_query(text: str) -> str:
    return " ".join(str(text).casefold().split())


def spec_sha256(items: List[Dict[str, Any]]) -> str:
    specs = {str(item["id"]): item.get("degradation") or {} for item in items}
    return hashlib.sha256(json.dumps(specs, sort_keys=True).encode("utf-8")).hexdigest()


class DegradedRetriever:
    def __init__(self, base: Any, spec: Optional[Dict[str, Any]] = None):
        spec = dict(spec or {})
        self.base = base
        self.hide = frozenset(spec.get("hide") or [])
        self.scope = spec.get("hide_scope") or "all"
        if self.scope not in SCOPES:
            raise ValueError(f"hide_scope must be one of {SCOPES}, not {self.scope!r}")
        if self.hide and self.scope == "question" and not spec.get("question"):
            raise ValueError("hide_scope 'question' needs the original question")
        self.question = normalise_query(spec.get("question") or "")
        self.inject = sorted(spec.get("inject") or [], key=lambda entry: int(entry["rank"]))
        for entry in self.inject:
            if int(entry["rank"]) < 1:
                raise ValueError("inject rank is 1-based")
        self.strip = bool(spec.get("strip_relations"))
        self.calls: List[Dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def hide_active(self, query: str) -> bool:
        if not self.hide:
            return False
        return self.scope == "all" or normalise_query(query) == self.question

    def _strip(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        return {**chunk, "relations": {}} if self.strip else chunk

    def retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        hiding = self.hide_active(query)
        if not hiding and not self.inject:
            chunks = self.base.retrieve(query, top_k)
        else:
            extra = (len(self.hide) if hiding else 0) + len(self.inject)
            chunks = self.base.retrieve(query, top_k + extra)
            if hiding:
                chunks = [chunk for chunk in chunks if chunk["node_id"] not in self.hide]
            injected = {entry["node_id"] for entry in self.inject}
            chunks = [chunk for chunk in chunks if chunk["node_id"] not in injected]
            for entry in self.inject:
                fetched = self.base.fetch(entry["node_id"])
                if fetched is None:
                    raise ValueError(f"inject node {entry['node_id']!r} is not in the graph")
                position = min(int(entry["rank"]) - 1, len(chunks))
                chunks.insert(position, {**fetched, "hop": None, "retrieved_by_vector": False, "injected": True})
            chunks = chunks[:top_k]
        self.calls.append({"query": query, "hide_active": hiding,
                           "returned": [chunk["node_id"] for chunk in chunks]})
        return [self._strip(chunk) for chunk in chunks]

    def ranking(self, query: str, top_k: int) -> List[str]:
        return [chunk["node_id"] for chunk in self.retrieve(query, top_k)]

    def fetch(self, node_id: str) -> Optional[Dict[str, Any]]:
        chunk = self.base.fetch(node_id)
        return self._strip(chunk) if chunk else chunk

    def relations(self, node_id: str) -> Dict[str, List[str]]:
        return self.base.relations(node_id)

    def as_record(self) -> Dict[str, Any]:
        return {**self.base.as_record(), "degradation": DEGRADATION_VERSION}
