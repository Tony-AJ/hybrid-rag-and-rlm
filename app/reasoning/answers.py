"""Answers over a knowledge base: loop, checks, citations (Stage 10 steps 3-4).

One request runs:

    1. the bounded SEARCH/ANSWER loop (loop 1.7) over the knowledge base,
    2. the answer checks (gate, relver-1.1, amb-1.0, cf-1.1) when enabled,
    3. citations: every sentence of the final answer is matched, without a model,
       to the evidence chunks that state its entities and numbers.

Facts are separated from uncertainty. A sentence is a fact when cited chunks
state every entity and number it names; otherwise it is listed as uncertain with
what no source states. An answer that cites several documents is a
multi-document answer; its sources are grouped per document.

Model errors are not caught here: the API maps them to HTTP statuses (429 rate
or quota, 504 timeout, 503 unavailable, 413 context too long, 502 malformed).
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from app.config import get_settings
from app.reasoning import loop as rloop
from app.reasoning.checks import pipeline
from app.reasoning.checks.relver import normalise
from app.reasoning.retrievers import KBRetriever
from app.reasoning.untrusted import remove_prompt_echo

logger = logging.getLogger("app.answers")

ANSWERS_VERSION = "product-answers-1.1"  # 1.1: evidence markers removed before the checks
CITATION_VERSION = "citations-1.0 (entities and numbers per sentence, greedy cover)"
MAX_QUESTION_CHARS = 2000
QUOTE_CHARS = 300

SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[\"'(\[A-Z0-9])|\n+")
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?![\w])")
WORD = re.compile(r"[a-z][a-z-]{3,}")
# Evidence markers a model sometimes copies into its answer ("[1]", "[2, 3]", "【1】", "【4†source】"). They
# number the prompt's evidence lines, mean nothing to a reader, and would be read as numbers the answer states.
MARKER = re.compile(r"\s*(?:\[\d+(?:\s*[,–-]\s*\d+)*\]|【\d+(?:\s*[,，–-]\s*\d+)*(?:†[^】]*)?】)")
STOP = {
    "this", "that", "with", "from", "which", "what", "have", "been", "were", "they", "their", "there",
    "into", "only", "also", "than", "then", "when", "where", "does", "will", "would", "should", "could",
    "about", "each", "other", "these", "those", "under", "over", "between", "both", "same", "such",
    "evidence", "answer", "states", "stated", "source", "document", "documents",
}  # fmt: skip


@dataclass
class AnswerRequest:
    question: str
    kb_id: str
    document_ids: Optional[List[str]] = None
    verified_only: bool = False
    min_confidence: float = 0.5
    max_steps: int = 3
    max_retrievals: int = 3
    top_k: int = 5
    verify: bool = True
    relation_verify: bool = True
    max_input_tokens: int = 24000
    max_output_tokens: int = 4000

    def __post_init__(self) -> None:
        self.question = (self.question or "").strip()
        if not self.question:
            raise ValueError("question must not be empty")
        if len(self.question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question exceeds {MAX_QUESTION_CHARS} characters")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be within [0, 1]")
        if self.document_ids is not None:
            self.document_ids = sorted(set(self.document_ids))


@dataclass
class Trace:
    """Everything one answer did, in order. Stored by the trace store (developer-only)."""

    answer_id: str
    events: List[Dict[str, Any]] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)
    run: Optional[rloop.LoopResult] = None  # the loop record (prompts, steps), for the trace store
    listener: Optional[Callable[[Dict[str, Any]], None]] = None  # progress streaming (SSE)

    def log(self, event: str, **fields: Any) -> None:
        entry = {"event": event, "t_ms": round((time.perf_counter() - self.started) * 1000, 3), **fields}
        self.events.append(entry)
        if self.listener is not None:
            try:
                self.listener(entry)
            except Exception:  # noqa: BLE001 - a lost progress event never fails the answer
                logger.debug("trace listener failed", exc_info=True)
        logger.info("answer %s", event, extra={"answer_id": self.answer_id, **_flat(fields)})


# Fields that can hold questions, document text, answers or model output. They are logged only with
# LOG_CONTENT=true (Stage 13 privacy); otherwise a log line says how long they were, never what they said.
CONTENT_FIELDS = ("before", "answer", "draft", "claim", "comment", "reason_text", "decision", "raw", "evidence")


def _flat(fields: Dict[str, Any]) -> Dict[str, Any]:
    """Log-record extras: scalars as is, the rest summarised, never prompt text."""
    out: Dict[str, Any] = {}
    log_content = get_settings().log_content
    for key, value in fields.items():
        if key in ("prompt", "text", "output", "question", "query", "message", "record", "model", "limits"):
            if log_content and key in ("question", "query") and isinstance(value, str):
                out[f"f_{key}"] = value[:300]
            continue
        if key in CONTENT_FIELDS and isinstance(value, str):
            out[f"f_{key}"] = value[:300] if log_content else f"<{len(value)} chars>"
        elif isinstance(value, (str, int, float, bool)) or value is None:
            out[f"f_{key}"] = value
        elif isinstance(value, (list, tuple, set)):
            out[f"f_{key}"] = list(value)[:20]
    return out


def new_id() -> str:
    return uuid.uuid4().hex


# ================================ Citations ===================================


def strip_markers(text: str) -> str:
    """The answer without evidence markers; the text is otherwise unchanged."""
    return MARKER.sub("", text) if text else text


def split_sentences(text: str) -> List[str]:
    parts = []
    for piece in SENTENCE_SPLIT.split(text or ""):
        piece = BULLET.sub("", piece).strip()
        if piece:
            parts.append(piece)
    return parts


def _numbers(text: str) -> Set[str]:
    return {n.replace(",", "") for n in NUMBER.findall(normalise(text))}


def _words(text: str) -> Set[str]:
    return {w for w in WORD.findall(normalise(text).lower()) if w not in STOP}


class _Chunk:
    def __init__(self, chunk: Dict[str, Any], registry: Any):
        self.raw = chunk
        self.id = chunk["node_id"]
        self.text = chunk.get("text") or ""
        self.entities = registry.mentions(self.text)
        self.numbers = _numbers(self.text)
        self.words = _words(self.text)

    def covers(self, keys: Set[Tuple[str, str]]) -> Set[Tuple[str, str]]:
        held = {"entity": self.entities, "number": self.numbers}
        return {k for k in keys if k[1] in held.get(k[0], ())}


def _quote(chunk: _Chunk, sentence_keys: Set[Tuple[str, str]], registry: Any) -> str:
    """The chunk sentence stating most of the cited keys (whole chunk text if it is short)."""
    best, best_score = chunk.text, -1
    for sentence in split_sentences(chunk.text):
        probe = _Chunk({"node_id": "", "text": sentence}, registry)
        score = len(probe.covers(sentence_keys))
        if score > best_score:
            best, best_score = sentence, score
    return best if len(best) <= QUOTE_CHARS else best[: QUOTE_CHARS - 1].rstrip() + "…"


def cite(answer: str, evidence: Sequence[Dict[str, Any]], registry: Any) -> Dict[str, Any]:
    """Facts, uncertain sentences and the citations behind them. Deterministic, no model."""
    chunks = [_Chunk(c, registry) for c in evidence if c.get("node_id")]
    seen_ids: Set[str] = set()
    chunks = [c for c in chunks if not (c.id in seen_ids or seen_ids.add(c.id))]
    citations: Dict[str, Dict[str, Any]] = {}
    facts: List[Dict[str, Any]] = []
    uncertain: List[Dict[str, Any]] = []

    def citation_number(chunk: _Chunk, keys: Set[Tuple[str, str]]) -> int:
        if chunk.id not in citations:
            source = dict(chunk.raw.get("source") or {})
            citations[chunk.id] = {
                "id": len(citations) + 1,
                "chunk_id": chunk.id,
                "document_id": source.get("document_id"),
                "filename": source.get("filename"),
                "title": source.get("title"),
                "page": source.get("page"),
                "section": source.get("section"),
                "quote": _quote(chunk, keys, registry),
            }
        return citations[chunk.id]["id"]

    for sentence in split_sentences(answer):
        keys = {("entity", e) for e in registry.mentions(sentence)} | {("number", n) for n in _numbers(sentence)}
        chosen: List[_Chunk] = []
        if keys:
            left = set(keys)
            while left:
                best = max(chunks, key=lambda c: len(c.covers(left)), default=None)
                if best is None or not best.covers(left):
                    break
                chosen.append(best)
                left -= best.covers(left)
        else:
            words = _words(sentence)
            if words:
                scored = [(len(words & c.words) / len(words), -i, c) for i, c in enumerate(chunks)]
                top = max(scored, default=None, key=lambda s: (s[0], s[1]))
                if top is not None and top[0] >= 0.5:
                    chosen, left = [top[2]], set()
                else:
                    left = {("words", "")}
            else:
                left = {("words", "")}
        numbers = [citation_number(c, keys) for c in chosen]
        entry = {"text": sentence, "citations": numbers}
        if not left:
            facts.append(entry)
            continue
        missing = sorted(registry.labels.get(k[1], k[1]) for k in left if k[0] == "entity")
        missing_numbers = sorted(k[1] for k in left if k[0] == "number")
        if missing or missing_numbers:
            why = "no evidence chunk states " + ", ".join(missing + missing_numbers)
        else:
            why = "no evidence chunk states this"
        uncertain.append({**entry, "why": why})

    cited = sorted(citations.values(), key=lambda c: c["id"])
    documents: List[Dict[str, Any]] = []
    by_doc: Dict[Any, Dict[str, Any]] = {}
    for c in cited:
        doc = by_doc.get(c["document_id"])
        if doc is None:
            doc = {"document_id": c["document_id"], "filename": c["filename"], "title": c["title"], "citations": []}
            by_doc[c["document_id"]] = doc
            documents.append(doc)
        doc["citations"].append(c["id"])
    return {
        "facts": facts,
        "uncertain": uncertain,
        "citations": cited,
        "documents": documents,
        "multi_document": len(documents) > 1,
    }


# ================================ Service =====================================


def _empty_citations() -> Dict[str, Any]:
    return {"facts": [], "uncertain": [], "citations": [], "documents": [], "multi_document": False}


def answer(
    ingestion: Any,
    provider: Any,
    request: AnswerRequest,
    trace: Optional[Trace] = None,
    loop_runner: Callable[..., rloop.LoopResult] = rloop.run_loop,
) -> Dict[str, Any]:
    """Answer one question over a knowledge base. Raises `LookupError` for an unknown KB."""
    started = time.perf_counter()
    trace = trace or Trace(new_id())
    db = ingestion.repos.db
    kb = ingestion.repos.kbs.get(request.kb_id)
    if kb is None:
        raise LookupError(f"no knowledge base {request.kb_id}")

    completed = {
        r["id"] for r in db.query("SELECT id FROM documents WHERE kb_id = ? AND status = 'completed'", (request.kb_id,))
    }
    warnings: List[str] = []
    scope = completed
    if request.document_ids is not None:
        missing = sorted(set(request.document_ids) - completed)
        if missing:
            warnings.append(f"not searched (not in this knowledge base or not completed): {missing}")
        scope = completed & set(request.document_ids)
    limits = rloop.Limits(
        max_steps=request.max_steps,
        max_retrievals=request.max_retrievals,
        top_k=request.top_k,
        max_input_tokens=request.max_input_tokens,
        max_output_tokens=request.max_output_tokens,
    )
    describe = getattr(provider, "describe", None)
    model = describe() if callable(describe) else {"provider": getattr(provider, "name", "unknown")}
    trace.log(
        "request",
        question=request.question,
        kb_id=request.kb_id,
        document_ids=request.document_ids,
        limits=limits.record(),
        verify=request.verify,
        relation_verify=request.relation_verify,
        model=model,
    )
    base = {
        "answer_id": trace.answer_id,
        "question": request.question,
        "kb_id": request.kb_id,
        "model": model,
        "limits": limits.record(),
        "warnings": warnings,
        "versions": {
            "answers": ANSWERS_VERSION,
            "loop": rloop.LOOP_VERSION,
            "checks": pipeline.CHECKS_VERSION if request.verify else None,
            "citations": CITATION_VERSION,
        },
    }

    if not scope:
        reason = "the knowledge base has no completed documents" + (" in the requested scope" if completed else "")
        trace.log("abstained", reason="empty_scope")
        return {
            **base,
            "answer": rloop.ABSTAIN,
            "status": "abstained",
            "abstained": True,
            "reason": reason,
            **_empty_citations(),
            "loop": {"stop_reason": "empty_scope", "abstain_reason": "empty_scope", "steps": 0, "draft": None},
            "checks": {"applied": False},
            "usage": {
                "retrieval_calls": 0,
                "generation_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            },
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }

    retriever = KBRetriever(
        ingestion,
        request.kb_id,
        sorted(scope) if request.document_ids is not None else None,
        request.verified_only,
        request.min_confidence,
    )
    run = loop_runner(retriever, provider, request.question, limits, log=trace.log)
    trace.run = run
    trace.log("evidence", ids=run.evidence_ids)
    cleaned = strip_markers(run.answer)
    if cleaned != run.answer:
        trace.log("markers_removed", before=run.answer[:500])
        run.answer = cleaned
    if not run.abstained:
        kept, echoed = remove_prompt_echo(run.answer)
        if echoed:  # the model recited its instructions (e.g. asked to by a document): never shown
            trace.log("prompt_echo_removed", sentences=len(echoed))
            run.answer = kept
            if not kept.strip():
                run.answer, run.abstained, run.abstain_reason = rloop.ABSTAIN, True, "prompt_echo"

    ctx = pipeline.kb_context(
        ingestion, request.kb_id, sorted(scope) if request.document_ids is not None else None, request.min_confidence
    )
    if request.verify and not run.abstained:
        checked = pipeline.run_checks(
            ctx, run.answer, request.question, run.prompts, relation_verify=request.relation_verify
        )
    else:
        checked = {
            "final_answer": run.answer,
            "status": "abstained" if run.abstained else "answered",
            "reason": run.abstain_reason if run.abstained else None,
            "checks": {
                "applied": False,
                "skipped": "the loop abstained" if run.abstained else "checks disabled (VERIFIER_ENABLED=false)",
            },
        }
    trace.log(
        "checks",
        status=checked["status"],
        reason=checked["reason"],
        changed=checked["final_answer"] != run.answer,
        record=checked["checks"],
    )

    final = checked["final_answer"]
    abstained = checked["status"] == "abstained"
    cited = _empty_citations() if abstained else cite(final, run.evidence, ctx.registry)
    if not abstained and not cited["facts"]:
        # Nothing in the answer is stated by the evidence the model saw: say so, do not present it as fact.
        warnings.append("no sentence of the answer is stated by the retrieved evidence")
    trace.log(
        "citations",
        facts=len(cited["facts"]),
        uncertain=len(cited["uncertain"]),
        chunks=[c["chunk_id"] for c in cited["citations"]],
        documents=[d["document_id"] for d in cited["documents"]],
    )
    reason = checked["reason"]
    if abstained and reason == "model_abstained" and run.abstain_reason:
        reason = run.abstain_reason
    result = {
        **base,
        "answer": final,
        "status": checked["status"],
        "abstained": abstained,
        "reason": reason,
        **cited,
        "loop": {
            "stop_reason": run.stop_reason,
            "abstain_reason": run.abstain_reason,
            "steps": len(run.steps),
            "draft": run.answer if run.answer != final else None,
        },
        "checks": checked["checks"],
        "usage": with_cost(run.usage()),
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
    }
    trace.log("done", status=result["status"], abstained=abstained, reason=reason, latency_ms=result["latency_ms"])
    return result


def with_cost(usage: Dict[str, Any]) -> Dict[str, Any]:
    """Add `cost_usd` from LLM_PRICE_*_PER_MTOK; None when no price is set (the provider's price is unknown)."""
    s = get_settings()
    if s.llm_price_input_per_mtok <= 0 and s.llm_price_output_per_mtok <= 0:
        return {**usage, "cost_usd": None}
    cost = (
        usage["input_tokens"] * s.llm_price_input_per_mtok + usage["output_tokens"] * s.llm_price_output_per_mtok
    ) / 1e6
    return {**usage, "cost_usd": round(cost, 6)}


def request_from_settings(settings: Any, **overrides: Any) -> AnswerRequest:
    """Defaults from settings (RLM_MAX_STEPS, RLM_MAX_RETRIEVALS, VERIFIER_ENABLED, RELATION_VERIFY)."""
    values = {
        "max_steps": settings.rlm_max_steps,
        "max_retrievals": settings.rlm_max_retrievals,
        "verify": settings.verifier_enabled,
        "relation_verify": settings.relation_verify,
        "max_input_tokens": getattr(settings, "question_max_input_tokens", 24000),
        "max_output_tokens": getattr(settings, "question_max_output_tokens", 4000),
    }
    values.update({k: v for k, v in overrides.items() if v is not None})
    return AnswerRequest(**values)


RESPONSE_FIELDS = (
    "answer",
    "status",
    "abstained",
    "reason",
    "facts",
    "uncertain",
    "citations",
    "documents",
    "multi_document",
    "checks",
    "loop",
    "usage",
    "warnings",
    "versions",
)


def trace_row(
    trace: Trace,
    request: AnswerRequest,
    result: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """The stored trace: summary columns plus every step, prompt, evidence id and decision."""
    run = trace.run
    model = (
        (result or {}).get("model")
        or next((e.get("model") for e in trace.events if e["event"] == "request"), None)
        or {}
    )
    usage = run.usage() if run is not None else {}
    record = {
        "request": asdict(request),
        "events": trace.events,
        "steps": run.steps if run is not None else [],
        "prompts": run.prompts if run is not None else [],
        "evidence": [
            {
                "chunk_id": c.get("node_id"),
                "hop": c.get("hop"),
                "retrieved_by_vector": c.get("retrieved_by_vector"),
                "source": c.get("source"),
            }
            for c in (run.evidence if run is not None else [])
        ],
        "response": {k: result.get(k) for k in RESPONSE_FIELDS} if result is not None else None,
    }
    return {
        "id": trace.answer_id,
        "kb_id": request.kb_id,
        "question": request.question,
        "status": result["status"] if result is not None else "error",
        "reason": result.get("reason") if result is not None else None,
        "error": error,
        "provider": model.get("provider"),
        "model": model.get("model"),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "latency_ms": result.get("latency_ms")
        if result is not None
        else round((time.perf_counter() - trace.started) * 1000, 3),
        "request_id": request_id,
        "record": record,
    }
