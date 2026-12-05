"""Completeness check cc-1.0 (PREREGISTRATION_R5.md).

One bounded step after the RLM loop's final answer. It asks the model whether the
draft names every item the question asks for. If not, one extra retrieval runs,
and the question is re-answered with loop 1.7's unchanged ANSWER_TEMPLATE over
the old evidence plus the new chunks. Loop 1.7 is not modified.

Cost: one generation call always; on SEARCH, one retrieval, plus one generation
call if the retrieval added any chunk.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List

from rlm.loop import ANSWER_TEMPLATE, format_evidence
from rlm.providers import prompt_template_sha256

CC_VERSION = "cc-1.0"

COMPLETE_TEMPLATE = """Check whether the draft answer names every item the question asks for.
Question: {question}
Draft answer: {draft}
Evidence:
{evidence}
If the question asks for a single item, or the evidence shows the draft already names every item, reply COMPLETE.
Otherwise reply SEARCH: followed by one short query that would find every item of the asked kind."""

TEMPLATE_HASHES = {"complete": prompt_template_sha256(COMPLETE_TEMPLATE),
                   "answer": prompt_template_sha256(ANSWER_TEMPLATE)}


def completeness_check(retriever: Any, provider: Any, question: str, draft: str,
                       evidence: List[Dict[str, Any]], top_k: int = 5) -> Dict[str, Any]:
    """Run cc-1.0 on one answered question. Returns the final answer and a trace."""
    trace: Dict[str, Any] = {"cc_version": CC_VERSION, "draft": draft, "generation_calls": 0, "retrieval_calls": 0,
                             "input_tokens": 0, "output_tokens": 0, "generation_latency_ms": 0.0}

    def generate(prompt: str) -> str:
        result = provider.generate(prompt)
        trace["generation_calls"] += 1
        trace["input_tokens"] += result.input_tokens or 0
        trace["output_tokens"] += result.output_tokens or 0
        trace["generation_latency_ms"] = round(trace["generation_latency_ms"] + result.latency_ms, 3)
        return result.text.strip()

    reply = generate(COMPLETE_TEMPLATE.format(question=question, draft=draft, evidence=format_evidence(evidence)))
    trace["check_reply"] = reply[:300]
    upper = reply.upper()
    if "SEARCH:" not in upper or upper.startswith("COMPLETE"):
        trace.update({"decision": "complete" if "COMPLETE" in upper else "unparsed", "final_answer": draft,
                      "added": [], "answer_changed": False})
        return trace

    query = reply[upper.index("SEARCH:") + len("SEARCH:"):].strip().splitlines()[0].strip() or question
    started = time.perf_counter()
    chunks = retriever.retrieve(query, top_k)
    trace["retrieval_latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    trace["retrieval_calls"] += 1
    present = {chunk["node_id"] for chunk in evidence}
    added = [chunk for chunk in chunks if chunk["node_id"] not in present]
    trace.update({"decision": "search", "query": query, "retrieved": [c["node_id"] for c in chunks],
                  "added": [c["node_id"] for c in added]})
    if not added:
        trace.update({"final_answer": draft, "answer_changed": False})
        return trace

    answer = generate(ANSWER_TEMPLATE.format(question=question, evidence=format_evidence(evidence + added)))
    answer = re.sub(r"^ANSWER:\s*", "", answer, flags=re.IGNORECASE).strip()
    trace.update({"final_answer": answer, "answer_changed": answer != draft})
    return trace
