"""The checks over a knowledge base: registry, claim verdicts and relation graph (Stage 10).

relver, amb-1.0, cf-1.1 and the schema gate need three things; for a research
corpus a hand-written schema supplies them, for a knowledge base the ingested
graph does:

- `KBRegistry`: entities (names typed by the extractor) and where a text names
  them (whole words, case and dash insensitive, as relver's registry).
- `KBVerifier`: a verdict for a claim `subject -[relation]-> object`, from the
  relations ingestion stored with their evidence sentence and verification:
    supported     a stored relation states it and its sentence names both ends
    contradicted  the knowledge base states this relation of the subject for
                  exactly one other entity of the object's type, and never this one
    unverified    stated only by an unverified extraction, by several other objects
                  (not exhaustive), or not at all
  The relation key is `relation:subject_type:object_type`, so relver's typed path
  search and completeness rule apply unchanged. Links lines the model saw
  (`<subject> <relation> -> <object>`) become the same typed claims, so a graph link
  is checked against the text like any other claim.
- `KBRelations`: typed out-edges per entity, for amb-1.0's graph walk.

`co_mentioned` pairs and relations below `min_confidence` are not relations here.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.reasoning.checks.relver import normalise

Claim = Tuple[str, str, str]
WEAK = {"co_mentioned"}


def _fold(text: str) -> str:
    return normalise(text or "").lower()


class KBRegistry:
    def __init__(self, db: Any, kb_id: str):
        rows = db.query("SELECT id, name, type FROM entities WHERE kb_id = ? ORDER BY id", (kb_id,))
        self.types: Dict[str, str] = {}
        self.labels: Dict[str, str] = {}
        self.aliases: Dict[str, List[str]] = {}
        self.by_name: Dict[str, List[str]] = {}
        self._patterns: Dict[str, Tuple[str, re.Pattern]] = {}
        for r in rows:
            folded = _fold(r["name"])
            if len(folded) < 3:
                continue
            self.types[r["id"]] = r["type"]
            self.labels[r["id"]] = r["name"]
            self.by_name.setdefault(folded, []).append(r["id"])
            self._patterns[r["id"]] = (folded, re.compile(rf"(?<![\w-]){re.escape(folded)}(?![\w-])"))

    def type_of(self, node_id: str) -> Optional[str]:
        return self.types.get(node_id)

    def mentions(self, text: str, etype: Optional[str] = None) -> Set[str]:
        folded = _fold(text)
        found: Set[str] = set()
        for node_id, (needle, pattern) in self._patterns.items():
            if etype is not None and self.types[node_id] != etype:
                continue
            if needle in folded and pattern.search(folded):
                found.add(node_id)
        return found

    def ids(self, name: str) -> List[str]:
        return self.by_name.get(_fold(name), [])


class KBVerifier:
    def __init__(
        self,
        db: Any,
        kb_id: str,
        registry: KBRegistry,
        min_confidence: float = 0.5,
        document_ids: Optional[Iterable[str]] = None,
    ):
        self.registry = registry
        self.db, self.kb_id = db, kb_id
        allowed = set(document_ids) if document_ids is not None else None
        rows = db.query(
            "SELECT r.subject_id, r.relation, r.object_id, r.verification, r.chunk_id, r.document_id, r.evidence,"
            " r.confidence FROM relations r JOIN documents d ON d.id = r.document_id"
            " WHERE r.kb_id = ? AND d.status = 'completed' AND r.confidence >= ?"
            " ORDER BY r.subject_id, r.relation, r.object_id, r.chunk_id",
            (kb_id, min_confidence),
        )
        self.rows: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        relations: Dict[str, Dict[str, str]] = {}
        for r in rows:
            if r["relation"] in WEAK or (allowed is not None and r["document_id"] not in allowed):
                continue
            stype, otype = registry.type_of(r["subject_id"]), registry.type_of(r["object_id"])
            if stype is None or otype is None:
                continue
            key = f"{r['relation']}:{stype}:{otype}"
            relations[key] = {"subject": stype, "object": otype, "check": "knowledge_base"}
            self.rows.setdefault((r["subject_id"], key), []).append(dict(r))
        self.schema = {"relations": relations}
        self._cache: Dict[Claim, Dict[str, Any]] = {}

    def verify(self, subject: str, relation: str, obj: str) -> Dict[str, Any]:
        key = (subject, relation, obj)
        if key not in self._cache:
            self._cache[key] = self._verify(subject, relation, obj)
        return self._cache[key]

    def _verify(self, subject: str, relation: str, obj: str) -> Dict[str, Any]:
        spec = self.schema["relations"].get(relation)
        if spec is None:
            return {"status": "unverified", "reason": "relation_not_in_knowledge_base"}
        if self.registry.type_of(subject) != spec["subject"] or self.registry.type_of(obj) != spec["object"]:
            return {"status": "unverified", "reason": "endpoint_type_mismatch"}
        rows = self.rows.get((subject, relation), [])
        own = [r for r in rows if r["object_id"] == obj]
        if any(r["verification"] == "supported" for r in own):
            row = next(r for r in own if r["verification"] == "supported")
            return {
                "status": "supported",
                "reason": "stated_in_source_text",
                "witness": row["chunk_id"],
                "document_id": row["document_id"],
                "evidence": row["evidence"],
            }
        if own:
            return {
                "status": "unverified",
                "reason": "extracted_but_not_stated_in_sentence",
                "witness": own[0]["chunk_id"],
            }
        stated = sorted({r["object_id"] for r in rows if r["verification"] == "supported"})
        if len(stated) == 1:
            row = next(r for r in rows if r["object_id"] == stated[0])
            return {
                "status": "contradicted",
                "reason": "source_states_another_entity",
                "witness": subject,
                "witness_names": stated,
                "evidence": row["evidence"],
                "document_id": row["document_id"],
            }
        if stated:
            return {"status": "unverified", "reason": "several_entities_stated_not_exhaustive", "witness": subject}
        return {"status": "unverified", "reason": "not_stated"}

    def link_claims(self, links: Iterable[Claim]) -> Set[Claim]:
        """Links lines (`chunk, "<subject> <relation>", object`) as typed entity claims."""
        out: Set[Claim] = set()
        for _chunk, head, target in links:
            subject_name, _, relation = head.rpartition(" ")
            for s in self.registry.ids(subject_name):
                for o in self.registry.ids(target):
                    key = f"{relation}:{self.registry.type_of(s)}:{self.registry.type_of(o)}"
                    out.add((s, key, o))
        return out


class KBRelations:
    """`relations(entity) -> {relation_key: [objects]}` for amb-1.0's graph."""

    def __init__(self, verifier: KBVerifier):
        self.out: Dict[str, Dict[str, List[str]]] = {}
        for (subject, key), rows in verifier.rows.items():
            self.out.setdefault(subject, {})[key] = sorted({r["object_id"] for r in rows})

    def relations(self, node_id: str) -> Dict[str, List[str]]:
        return self.out.get(node_id, {})
