"""The answer checks in order, for a knowledge base or a schema corpus (Stage 10 steps 3-5).

    1. evidence gate (gate-1.0-schema)   names the answer adds must be in received text
    2. relation verification (relver-1.1, flag RELATION_VERIFY)
                                          every relation on the path from the question's
                                          entities to the answer's is checked against
                                          source text; contradicted claims are dropped
                                          only if the rest is supported and complete,
                                          otherwise the answer abstains
    3. ambiguity (amb-1.0)                several text-supported answers -> enumerate
    4. conflicts (cf-1.1)                 documents give different values -> say so

No check calls a model. Each reads only what the model received (the recorded
prompts) and the store. Every decision is recorded with its reason.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.reasoning.checks import ambiguity, conflict, gate, kb, relver

CHECKS_VERSION = "product-checks-1.0 (gate-1.0-schema, relver-1.1, amb-1.0, cf-1.1)"
ABSTAIN = relver.ABSTAIN
RELVER_REASONS = {
    "nothing_supported_remains": "the source text contradicts the answer and nothing else is supported",
    "remaining_answer_incomplete": "the source text contradicts part of the answer; the rest would be incomplete",
}


@dataclass
class CheckContext:
    registry: Any
    verifier: Any
    graph: Any  # amb-1.0 graph
    source: Any  # object with relations(node) for amb-1.0
    kind: str


def corpus_context(schema_path: Path, texts: Dict[str, str], retriever: Any) -> CheckContext:
    """A research corpus (node store) with its relation schema."""
    schema = relver.load_schema(schema_path)
    registry = relver.Registry(schema, texts)

    def fetch_text(node: str) -> Optional[str]:
        chunk = retriever.fetch(node)
        return chunk.get("text") if chunk else None

    verifier = relver.Verifier(schema, registry, fetch_text, retriever.relations)
    return CheckContext(registry, verifier, ambiguity.Graph(retriever, registry.types), retriever, "schema")


_kb_cache: Dict[tuple, CheckContext] = {}
_kb_lock = threading.Lock()


def kb_context(
    ingestion: Any, kb_id: str, document_ids: Optional[Iterable[str]] = None, min_confidence: float = 0.5
) -> CheckContext:
    """A knowledge base; cached per document versions, so new or deleted documents rebuild it."""
    db = ingestion.repos.db
    versions = tuple(
        (r["id"], r["updated_at"])
        for r in db.query(
            "SELECT id, updated_at FROM documents WHERE kb_id = ? AND status = 'completed' ORDER BY id", (kb_id,)
        )
    )
    docs = None if document_ids is None else tuple(sorted(document_ids))
    key = (kb_id, versions, docs, min_confidence)
    with _kb_lock:
        if key in _kb_cache:
            return _kb_cache[key]
    registry = kb.KBRegistry(db, kb_id)
    verifier = kb.KBVerifier(db, kb_id, registry, min_confidence, docs)
    source = kb.KBRelations(verifier)
    ctx = CheckContext(registry, verifier, ambiguity.Graph(source, registry.types), source, "knowledge_base")
    with _kb_lock:
        if len(_kb_cache) >= 16:
            _kb_cache.pop(next(iter(_kb_cache)))
        _kb_cache[key] = ctx
    return ctx


def _labels(registry: Any, ids: Iterable[str]) -> List[str]:
    return [registry.labels.get(i, i) for i in ids]


def run_checks(
    ctx: CheckContext, answer: str, question: str, prompts: List[str], relation_verify: bool = True
) -> Dict[str, Any]:
    started = time.perf_counter()
    record: Dict[str, Any] = {"version": CHECKS_VERSION, "applied": True, "relation_verify": relation_verify}
    status, reason, final = "answered", None, answer

    if relver.ABSTAIN in relver.normalise(answer).upper():
        record["skipped"] = "the answer already abstains"
        status, reason = "abstained", "model_abstained"
    else:
        g = gate.gate(answer, question, prompts, ctx.registry)
        record["gate"] = {"decision": g["decision"], "unsupported": _labels(ctx.registry, g["unsupported"])}
        if g["decision"] == "abstain":
            status, final = "abstained", ABSTAIN
            reason = (
                "the answer names "
                + ", ".join(record["gate"]["unsupported"])
                + ", which no evidence it received states"
            )
        else:
            if relation_verify:
                rel = relver.verify_answer(answer, question, prompts, ctx.verifier)
                record["relver"] = {
                    "decision": rel["decision"],
                    "reason": rel["reason"],
                    "contradicted": _labels(ctx.registry, rel.get("contradicted", [])),
                    "unverified": _labels(ctx.registry, rel.get("unverified", [])),
                    "entities": {
                        ctx.registry.labels.get(e, e): {"status": info["status"], "path": info["path"]}
                        for e, info in rel.get("entities", {}).items()
                    },
                }
                final = rel["final_answer"]
                if rel["decision"] == "abstain":
                    status = "abstained"
                    reason = (
                        "the relation to "
                        + ", ".join(record["relver"]["unverified"])
                        + " is not stated by the source text"
                        if rel["reason"] == "unverified_entities"
                        else RELVER_REASONS.get(rel["reason"], rel["reason"])
                    )
                elif rel["decision"] == "drop":
                    status = "corrected"
                    reason = (
                        "removed " + ", ".join(record["relver"]["contradicted"]) + ": the source text contradicts it"
                    )
            if status not in ("abstained",):
                a = ambiguity.check(final, question, ctx.verifier, ctx.source, ctx.graph)
                record["ambiguity"] = {
                    "decision": a["decision"],
                    "reason": a["reason"],
                    "candidates": {t: _labels(ctx.registry, c) for t, c in (a.get("candidates") or {}).items()},
                }
                if a["decision"] == "enumerate":
                    final, status, reason = a["final_answer"], "ambiguous", "several entities match the question"
                c = conflict.check(final, question, prompts, ctx.registry)
                record["conflict"] = {"decision": c["decision"], "reason": c["reason"], "conflicts": c.get("conflicts")}
                if c["decision"] == "flag":
                    final, status, reason = c["final_answer"], "conflict", "the documents give different values"
    record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    record["changed"] = final != answer
    return {"final_answer": final, "status": status, "reason": reason, "checks": record}
