"""Exact-identifier retrieval idx-1.0 (PREREGISTRATION_R7.md, R7b).

R4 found that dense retrieval does not resolve exact identifiers: D searched for
"event_AE-2026-016 details" and got unrelated standards, which caused 5 of its 6
Northvale misses. idx-1.0 wraps any retriever with an exact-match index:

1. Identifier tokens are read from the query: an upper-case code with a dash and a
   digit (AE-2026-016, PRT-409, MP-101, TX-440), also when written inside a node
   id (event_AE-2026-016).
2. Each token's defining chunk is looked up: a node whose id ends with the token,
   or else the chunk that states the token earliest (within its first 80 chars).
3. Minimal change. A defining chunk that the wrapped retriever already returned
   stays where it is. A missing one replaces the lowest-ranked result. A query
   whose defining chunks were all retrieved gets the wrapped result unchanged,
   byte for byte.

No model call, no domain rule: the token pattern and the "earliest statement" rule
are corpus-independent.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

IDX_VERSION = "idx-1.0"
IDENTIFIER = re.compile(r"(?<![A-Za-z0-9-])([A-Z][A-Z0-9]{0,5}(?:-[A-Z0-9]+)*-[0-9][A-Z0-9]*(?:-[A-Z0-9]+)*)(?![A-Za-z0-9-])")
DEFINING_WINDOW = 80


def identifiers(text: str) -> List[str]:
    seen: List[str] = []
    for token in IDENTIFIER.findall(text or ""):
        if token not in seen:
            seen.append(token)
    return seen


class IdIndex:
    """token -> defining node id, built once from node texts."""

    def __init__(self, texts: Dict[str, str]):
        self.defining: Dict[str, str] = {}
        earliest: Dict[str, tuple] = {}
        for node_id in sorted(texts):
            suffix = node_id.split("_", 1)[-1]
            if IDENTIFIER.fullmatch(suffix):
                self.defining[suffix] = node_id
            for match in IDENTIFIER.finditer(texts[node_id] or ""):
                if match.start() > DEFINING_WINDOW:
                    break
                token = match.group(1)
                if token not in earliest or match.start() < earliest[token][0]:
                    earliest[token] = (match.start(), node_id)
        for token, (_, node_id) in earliest.items():
            self.defining.setdefault(token, node_id)

    def lookup(self, query: str) -> List[str]:
        nodes: List[str] = []
        for token in identifiers(query):
            node = self.defining.get(token)
            if node and node not in nodes:
                nodes.append(node)
        return nodes


class IdBoostRetriever:
    """Wraps a retriever (retrieve / fetch / relations) with idx-1.0."""

    def __init__(self, base: Any, index: IdIndex):
        self.base = base
        self.index = index
        self.name = f"{getattr(base, 'name', 'retriever')}+idx"

    def retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        results = list(self.base.retrieve(query, top_k))
        present = {chunk["node_id"] for chunk in results}
        missing = [node for node in self.index.lookup(query) if node not in present][:top_k]
        if not missing:
            return results
        added = [chunk for chunk in (self.base.fetch(node) for node in missing) if chunk]
        for chunk in added:
            chunk = dict(chunk, hop=0, retrieved_by_vector=False, retrieved_by_id=True)
            if len(results) >= top_k:
                # Replace the lowest-ranked result that is not itself an exact-ID hit.
                victim = max(i for i, c in enumerate(results) if not c.get("retrieved_by_id"))
                results.pop(victim)
            results.append(chunk)
        return results

    def fetch(self, node_id: str) -> Optional[Dict[str, Any]]:
        return self.base.fetch(node_id)

    def relations(self, node_id: str) -> Dict[str, List[str]]:
        return self.base.relations(node_id)
