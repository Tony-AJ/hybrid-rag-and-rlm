"""Answer checks for `/rlm/ask` (VERIFIER_ENABLED) and the LLM timeout (LLM_TIMEOUT_S).

The checks are the approved post-answer pipeline from R6-R8, applied in order:

1. evidence gate: gate-1.0 on Meridian (station names), gate-1.0-schema elsewhere;
2. relver-1.1: relation claims checked against chunk text;
3. amb-1.0: more than one text-supported answer -> enumerate them;
4. cf-1.1: documents state different values -> report the conflict.

Each check reads only what the model received (the recorded prompts) and the corpus
graph; none makes a model call. A corpus without a relation schema gets no checks,
and the response says so rather than pretending they ran.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Dict, List, Optional

from rlm import ambiguity as amb
from rlm import conflict_v11 as cf
from rlm import loop_evidence as ea
from rlm import relation_verifier_v11 as rv
from rlm import robustness_scoring as r1s
from rlm import robustness_scoring_r4 as r4s

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    "meridian-transit-v1": ROOT / "benchmark_corpora/meridian/robustness/relation_schema_v11.json",
    "northvale-hospital-v1": ROOT / "benchmark_corpora/northvale/robustness/relation_schema_v11.json",
}
CHECKS_VERSION = "checks-1.0 (gate, relver-1.1, amb-1.0, cf-1.1)"


class LLMTimeout(RuntimeError):
    """The model did not answer within LLM_TIMEOUT_S."""


class GuardedProvider:
    """Records every prompt (the checks read what the model received) and bounds each call.

    The research providers have no timeout of their own and are frozen code, so the
    bound is applied here: a call that exceeds `timeout_s` raises LLMTimeout. The
    worker thread is left to finish in the background; its result is discarded.
    """

    _pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="llm")

    def __init__(self, provider: Any, timeout_s: float):
        self.provider = provider
        self.config = provider.config
        self.EVALUATIVE = bool(getattr(provider, "EVALUATIVE", True))
        self.timeout_s = timeout_s
        self.prompts: List[str] = []

    def list_models(self) -> List[str]:
        return self.provider.list_models()

    def verify_model(self) -> Dict[str, Any]:
        return self.provider.verify_model()

    def generate(self, prompt: str):
        self.prompts.append(prompt)
        future = self._pool.submit(self.provider.generate, prompt)
        try:
            return future.result(timeout=self.timeout_s)
        except FutureTimeout as exc:
            raise LLMTimeout(f"the model did not answer within {self.timeout_s:g} s") from exc


class AnswerChecker:
    """Checks for one corpus, built once from its graph."""

    def __init__(self, corpus_id: str, service: Any, retriever: Any):
        self.corpus_id = corpus_id
        self.schema = rv.load_schema(SCHEMAS[corpus_id])
        graph = service.graph_db.graph
        texts = {str(n): graph.nodes[n].get("text") or "" for n in graph.nodes}
        self.registry = rv.Registry(self.schema, texts)
        self.retriever = retriever
        self.graph = amb.Graph(retriever, self.registry.types)
        self.universe = None
        if corpus_id == "meridian-transit-v1":
            from rlm.evaluate import station_universe

            self.universe = station_universe(service)

    def verifier(self) -> rv.Verifier:
        def fetch_text(node: str) -> Optional[str]:
            chunk = self.retriever.fetch(node)
            return chunk.get("text") if chunk else None

        return rv.Verifier(self.schema, self.registry, fetch_text, self.retriever.relations)

    def run(self, answer: str, question: str, prompts: List[str]) -> Dict[str, Any]:
        started = time.perf_counter()
        received = r1s.received_evidence(prompts)["text"].split("\n")
        if self.universe is not None:
            gate = ea.sufficiency_gate(answer, question, received, self.universe, [])
        else:
            gate = r4s.schema_gate(answer, question, received, self.registry)
        record: Dict[str, Any] = {"version": CHECKS_VERSION, "applied": True, "gate": {"decision": gate["decision"]}}
        if gate["decision"] == "abstain":
            final = ea.ABSTAIN_ANSWER
            record["stopped_at"] = "gate"
        else:
            verifier = self.verifier()
            rel = rv.verify_answer(answer, question, prompts, verifier)
            record["relver"] = {"decision": rel.get("decision"), "reason": rel.get("reason")}
            final = rel["final_answer"]
            a = amb.check(final, question, verifier, self.retriever, self.graph)
            record["ambiguity"] = {"decision": a["decision"], "candidates": a.get("candidates")}
            c = cf.check(a["final_answer"], question, prompts, self.registry)
            record["conflict"] = {"decision": c["decision"], "conflicts": c.get("conflicts")}
            final = c["final_answer"]
        record["changed"] = final != answer
        record["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return {"final_answer": final, "checks": record}


_checkers: Dict[str, AnswerChecker] = {}
_lock = threading.Lock()


def checker_for(corpus_id: str, service: Any, retriever: Any) -> Optional[AnswerChecker]:
    if corpus_id not in SCHEMAS:
        return None
    if corpus_id not in _checkers:
        with _lock:
            if corpus_id not in _checkers:
                _checkers[corpus_id] = AnswerChecker(corpus_id, service, retriever)
    return _checkers[corpus_id]


def apply(
    enabled: bool, corpus_id: str, service: Any, retriever: Any, answer: str, question: str, prompts: List[str]
) -> Dict[str, Any]:
    if not enabled:
        return {"final_answer": answer, "checks": {"applied": False, "reason": "VERIFIER_ENABLED=false"}}
    checker = checker_for(corpus_id, service, retriever)
    if checker is None:
        return {"final_answer": answer, "checks": {"applied": False, "reason": f"no relation schema for {corpus_id}"}}
    return checker.run(answer, question, prompts)
