"""The bounded SEARCH / ANSWER loop for the product path (Stage 10 step 2).

The control flow and the four prompt templates are loop 1.7's (`rlm/loop.py`,
frozen), the loop behind the Phase 2 D result. They are copied, not imported
(ADR-0001), and their SHA-256 hashes are asserted equal to the research ones by a
test, so a prompt edit cannot slip in unnoticed. The replay regression drives
this loop with the recorded Phase 2 model outputs and requires the same searches,
the same evidence and the same answers.

Added for production, none of which changes a Phase 2 episode:

- input and output token budgets per request: a call that would exceed the
  input budget is not made (estimated at 4 characters per token, a conservative
  over-estimate for English);
- a repeated identical search (normalised) is not retrieved again; the loop
  answers from the evidence it has;
- malformed output: an empty decision or an empty answer is answered once more
  with the answer template; still empty, the result is an abstention;
- every stop has a reason, and an abstention has a reason the user can read;
- per-step trace: query, retrieved and new evidence, the raw decision, parsed
  action, tokens and latency; grounding fetches that fail are recorded.

Provider and retrieval errors propagate: a swallowed error would look like a
confident answer.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

LOOP_VERSION = "product-loop-1.0 (loop 1.7 templates and control flow)"
ABSTAIN = "INSUFFICIENT EVIDENCE"

ANSWER_TEMPLATE = """Answer using only the evidence.
Question: {question}
Evidence:
{evidence}
Rules:
- Give the exact identifiers and one short sentence.
- Do not add unsupported facts.
- If evidence is insufficient, reply exactly: INSUFFICIENT EVIDENCE.
Answer:"""

DECIDE_TEMPLATE = """Determine whether the evidence answers the question.
Question: {question}
Evidence:
{evidence}
If sufficient, reply STOP.
Otherwise, reply SEARCH: followed by one short query."""

STEP_TEMPLATE = """Answer using only the evidence, or ask for more.
Question: {question}
Evidence:
{evidence}
If the evidence answers the question, reply ANSWER: followed by the exact identifiers and one short sentence. Do not add unsupported facts.
Otherwise, reply SEARCH: followed by one short query."""  # noqa: E501 (the research template, byte for byte)

GROUND_TEMPLATE = """Check the draft answer against the evidence.
Question: {question}
Draft answer: {draft}
Evidence:
{evidence}
Reply with the corrected answer: the exact identifiers and one short sentence. Do not add unsupported facts."""

GROUNDING_MODES = ("full", "lean", "off")


def template_sha256(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


TEMPLATE_HASHES = {
    "answer": template_sha256(ANSWER_TEMPLATE),
    "decide": template_sha256(DECIDE_TEMPLATE),
    "step": template_sha256(STEP_TEMPLATE),
    "ground": template_sha256(GROUND_TEMPLATE),
}


@dataclass
class Limits:
    max_steps: int = 3
    max_retrievals: int = 3
    top_k: int = 5
    max_evidence_chunks: int = 12
    max_grounding_chunks: int = 4
    max_input_tokens: int = 24000
    max_output_tokens: int = 4000
    merge_decide_answer: bool = True
    full_links: bool = False
    grounding: str = "lean"  # Phase 2 D used lean grounding

    def __post_init__(self) -> None:
        if self.grounding not in GROUNDING_MODES:
            raise ValueError(f"grounding must be one of {GROUNDING_MODES}")
        for name in (
            "max_steps",
            "max_retrievals",
            "top_k",
            "max_evidence_chunks",
            "max_input_tokens",
            "max_output_tokens",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_grounding_chunks < 0:
            raise ValueError("max_grounding_chunks must be >= 0")

    def record(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LoopResult:
    question: str
    answer: str = ""
    abstained: bool = False
    abstain_reason: Optional[str] = None
    stop_reason: str = "unknown"
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    prompts: List[str] = field(default_factory=list)
    retrieval_calls: int = 0
    generation_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    stage_costs: Dict[str, Dict[str, float]] = field(default_factory=dict)
    providers_used: List[str] = field(default_factory=list)

    @property
    def evidence_ids(self) -> List[str]:
        return [c["node_id"] for c in self.evidence]

    def usage(self) -> Dict[str, Any]:
        return {
            "retrieval_calls": self.retrieval_calls,
            "generation_calls": self.generation_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "retrieval_ms": round(self.retrieval_ms, 3),
            "generation_ms": round(self.generation_ms, 3),
            "by_stage": self.stage_costs,
            "providers": sorted(set(self.providers_used)),
        }


class BudgetExhausted(Exception):
    pass


TYPOGRAPHIC_DASHES = re.compile(r"[‐-―−]")


def cited_link_targets(answer: str, evidence: List[Dict[str, Any]]) -> List[str]:
    """Linked nodes the answer names that are not yet in the evidence (loop 1.7)."""
    text = TYPOGRAPHIC_DASHES.sub("-", answer)
    present = {chunk["node_id"] for chunk in evidence}
    cited: List[str] = []
    for chunk in evidence:
        for targets in (chunk.get("relations") or {}).values():
            for target in targets:
                if target in present or target in cited:
                    continue
                code = target.split("_", 1)[-1]
                if target in text or re.search(rf"(?<![\w-]){re.escape(code)}(?![\w-])", text):
                    cited.append(target)
    return cited


def format_evidence(chunks: List[Dict[str, Any]], compact_links: bool = True) -> str:
    """Evidence block for a prompt (loop 1.7): each connected pair linked once."""
    present = {chunk["node_id"] for chunk in chunks}
    shown: set = set()
    lines = []
    for index, chunk in enumerate(chunks, 1):
        line = f"[{index}] ({chunk['node_id']}) {chunk['text']}"
        relations: Dict[str, List[str]] = {}
        for edge_type, targets in (chunk.get("relations") or {}).items():
            kept = []
            for target in targets:
                pair = frozenset((chunk["node_id"], target))
                if compact_links and target in present and pair in shown:
                    continue
                shown.add(pair)
                kept.append(target)
            if kept:
                relations[edge_type] = kept
        if relations:
            line += " Links: " + "; ".join(
                f"{edge_type} -> {', '.join(targets)}" for edge_type, targets in relations.items()
            )
        lines.append(line)
    return "\n".join(lines)


def normalise_query(query: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s/-]", " ", query.lower())).strip()


def is_abstention(text: str) -> bool:
    return ABSTAIN in TYPOGRAPHIC_DASHES.sub("-", text or "").upper()


def run_loop(retriever: Any, provider: Any, question: str, limits: Limits, log: Any = None) -> LoopResult:
    """One bounded episode. `log(event, **fields)` receives every step when given."""
    run = LoopResult(question=question)
    evidence: List[Dict[str, Any]] = []
    seen: set = set()
    searched: set = set()
    current_query = question

    def emit(event: str, **fields: Any) -> None:
        if log is not None:
            log(event, **fields)

    def generate(prompt: str, stage: str):
        estimate = len(prompt) // 4 + 1
        if run.input_tokens + estimate > limits.max_input_tokens:
            raise BudgetExhausted("input_token_budget_exhausted")
        if run.output_tokens >= limits.max_output_tokens:
            raise BudgetExhausted("output_token_budget_exhausted")
        result = provider.generate(prompt)
        run.prompts.append(prompt)
        run.generation_calls += 1
        run.input_tokens += result.input_tokens or 0
        run.output_tokens += result.output_tokens or 0
        run.generation_ms += result.latency_ms
        run.providers_used.append(f"{result.provider}/{result.model}")
        cost = run.stage_costs.setdefault(stage, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0.0})
        cost["calls"] += 1
        cost["input_tokens"] += result.input_tokens or 0
        cost["output_tokens"] += result.output_tokens or 0
        cost["latency_ms"] = round(cost["latency_ms"] + result.latency_ms, 3)
        emit(
            "generation",
            stage=stage,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            provider=result.provider,
            model=result.model,
            latency_ms=result.latency_ms,
            fallback_from=getattr(result, "fallback_from", []),
        )
        return result

    budget_stop: Optional[str] = None
    try:
        for step in range(1, limits.max_steps + 1):
            if run.retrieval_calls >= limits.max_retrievals:
                run.stop_reason = "retrieval_budget_exhausted"
                break
            key = normalise_query(current_query)
            if key in searched:
                run.steps.append({"step": step, "query": current_query, "decision": "repeated_search_blocked"})
                run.stop_reason = "repeated_search"
                emit("search_blocked", query=current_query)
                break
            searched.add(key)

            started = time.perf_counter()
            chunks = retriever.retrieve(current_query, limits.top_k)
            elapsed = (time.perf_counter() - started) * 1000
            run.retrieval_ms += elapsed
            run.retrieval_calls += 1

            added = []
            for chunk in chunks:
                if chunk["node_id"] not in seen and len(evidence) < limits.max_evidence_chunks:
                    seen.add(chunk["node_id"])
                    evidence.append(chunk)
                    added.append(chunk["node_id"])
            record: Dict[str, Any] = {
                "step": step,
                "query": current_query,
                "retrieved": [chunk["node_id"] for chunk in chunks],
                "new_evidence": added,
                "retrieval_ms": round(elapsed, 3),
            }
            emit("search", step=step, query=current_query, retrieved=record["retrieved"], new_evidence=added)

            if step == limits.max_steps or run.retrieval_calls >= limits.max_retrievals:
                record["decision"] = "bounds_reached"
                run.steps.append(record)
                run.stop_reason = "step_budget_exhausted" if step == limits.max_steps else "retrieval_budget_exhausted"
                break

            template = STEP_TEMPLATE if limits.merge_decide_answer else DECIDE_TEMPLATE
            result = generate(
                template.format(question=question, evidence=format_evidence(evidence, not limits.full_links)), "step"
            )
            decision = result.text.strip()
            record["decision"] = decision[:500]
            upper = decision.upper()
            wants_search = "SEARCH:" in upper and not upper.startswith(("STOP", "ANSWER:"))
            if not decision:
                record["action"] = "malformed_empty"
            elif wants_search:
                record["action"] = "search"
            elif upper.startswith("ANSWER:"):
                record["action"] = "answer"
            elif upper.startswith("STOP"):
                record["action"] = "stop"
            else:
                record["action"] = "free_text_answer"
            run.steps.append(record)
            if not wants_search:
                run.stop_reason = "model_stopped"
                if limits.merge_decide_answer:
                    run.answer = re.sub(r"^ANSWER:\s*", "", decision, flags=re.IGNORECASE).strip()
                break
            current_query = decision[upper.index("SEARCH:") + len("SEARCH:") :].strip() or question

        if not run.answer:
            result = generate(
                ANSWER_TEMPLATE.format(question=question, evidence=format_evidence(evidence, not limits.full_links)),
                "answer",
            )
            run.answer = result.text.strip()

        grounding = cited_link_targets(run.answer, evidence)[: limits.max_grounding_chunks]
        if grounding and limits.grounding == "off":
            run.steps.append({"step": "grounding", "mode": "off", "cited_from_links_unverified": grounding})
        fetched: List[Dict[str, Any]] = []
        failed: List[str] = []
        resolved: set = set()  # cited targets whose text was fetched
        if grounding and limits.grounding != "off":
            present = [c["node_id"] for c in evidence]
            for target in grounding:
                chunk = retriever.fetch(target, exclude=present + [c["node_id"] for c in fetched])
                if chunk is None:
                    failed.append(target)
                    continue
                resolved.add(target)
                if chunk["node_id"] not in {c["node_id"] for c in fetched}:
                    fetched.append(chunk)
        if failed:
            run.steps.append({"step": "grounding_fetch", "failed": failed})
            emit("fetch_failed", targets=failed)
        if fetched:
            draft = run.answer
            fetched_ids = {chunk["node_id"] for chunk in fetched}
            prompt = ""
            if limits.grounding == "lean":
                citing = [
                    chunk
                    for chunk in evidence
                    if any(t in resolved for ts in (chunk.get("relations") or {}).values() for t in ts)
                ]
                prompt = GROUND_TEMPLATE.format(
                    question=question, draft=draft, evidence=format_evidence(citing + fetched, not limits.full_links)
                )
            evidence.extend(fetched)
            if limits.grounding == "full":
                prompt = ANSWER_TEMPLATE.format(
                    question=question, evidence=format_evidence(evidence, not limits.full_links)
                )
            result = generate(prompt, "grounding")
            run.answer = result.text.strip()
            run.steps.append(
                {
                    "step": "grounding",
                    "mode": limits.grounding,
                    "cited_from_links": sorted(fetched_ids),
                    "answer_before_grounding": draft[:300],
                    "answer_changed": run.answer != draft,
                }
            )
    except BudgetExhausted as exc:
        budget_stop = str(exc)

    run.evidence = evidence
    if budget_stop:
        run.stop_reason = budget_stop
        if not run.answer:
            run.abstained, run.abstain_reason, run.answer = True, budget_stop, ABSTAIN
    if not run.answer.strip():
        run.abstained, run.abstain_reason, run.answer = True, "empty_model_output", ABSTAIN
    elif is_abstention(run.answer):
        run.abstained = True
        run.abstain_reason = run.abstain_reason or ("no_evidence" if not evidence else "model_abstained")
    if run.stop_reason == "unknown":
        run.stop_reason = "completed"
    emit("loop_done", stop_reason=run.stop_reason, abstained=run.abstained, abstain_reason=run.abstain_reason)
    return run
