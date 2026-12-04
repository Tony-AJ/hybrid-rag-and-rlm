"""Build dataset r3-1.0 for robustness experiment R3 (PREREGISTRATION_R3.md).

Applies the preregistered selection rule to dataset v1.1, the clean graph and
the frozen Phase 2 answers. No model calls; nothing but the output file is
written. Re-running it on unchanged inputs reproduces the file byte for byte.

    python -m experiments.build_r3_dataset            # write the dataset
    python -m experiments.build_r3_dataset --check    # report eligibility only
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark as bench  # noqa: E402
from experiments import architecture_benchmark as ab  # noqa: E402
from experiments import retrieval_degradation as rd  # noqa: E402
from rlm import evaluate as rlm_eval  # noqa: E402
from rlm import loop as rlm_loop  # noqa: E402

DATASET_VERSION = "r3-1.0"
OUT_PATH = ROOT / "benchmark_corpora" / "meridian" / "robustness" / "retrieval_failures.json"
PHASE2_FROZEN_RESULT = ROOT / "experiment_architecture_benchmark_meridian-transit-v1_groq_phase2_frozen.json"
TOP_K = 5
FIRST_ID = 3001
PER_CASE = 8
PER_STRATUM = 2
VECTOR_POOL = 40

# Strata, in selection order. Station factual (ids 1-12) and policy factual
# (19-20) are excluded: their predicate values are shared by other chunks
# (six stations have 3 platforms and a 2009 refurbishment; PL-A and PL-B both
# require a countersign by a named holder), so a wrong chunk could satisfy
# the scorer and an intervention could not be shown to remove the answer.
STRATA = {
    "line": lambda item: 13 <= item["id"] <= 18,
    "cause": lambda item: item["category"] == "1-hop graph (cause)",
    "two_hop": lambda item: item["category"].startswith("2-hop"),
    "authorisation": lambda item: item["category"] == "1-hop graph (authorisation)",
    "adjacency": lambda item: item["category"] == "1-hop graph (adjacency)",
}
CASE_STRATA = {
    "R3a": ("line", "cause", "two_hop", "authorisation"),
    "R3b": ("authorisation", "adjacency"),
    "R3c": ("two_hop",),
    "R3d": ("line", "cause", "two_hop", "authorisation"),
}
CASE_DESCRIPTIONS = {
    "R3a": "Question-phrasing miss: every chunk whose text or links carry the answer is dropped from "
           "rankings for the original question only; a reformulated query is ranked normally.",
    "R3b": "Text miss, link visible: chunks whose text states the answer are dropped from every ranking, "
           "but the answer's node id stays visible in a retrieved chunk's Links line and fetch() still works.",
    "R3c": "Metadata loss: chunks are retrieved as usual but carry no graph relations, so no Links line "
           "reaches the model.",
    "R3d": "Similar but wrong chunk: one chunk of the same type, not carrying the answer, is inserted at "
           "rank 1 of every ranking.",
}


# ============================== Corpus helpers ==============================


class Corpus:
    def __init__(self) -> None:
        self.corpus = bench.resolve_corpus("meridian-transit-v1")
        self.v11, self.v11_prov = bench.load_dataset(self.corpus)
        self.service = bench.build_service(self.corpus)
        self.frozen = rlm_loop.load_frozen_retrieval_config()
        self.base = ab.build_retrievers(self.service, self.frozen)
        self.graph = self.service.graph_db.graph
        self.texts = {str(node): self.graph.nodes[node].get("text") or "" for node in self.graph.nodes}
        self.folded = {node: rlm_eval.fold_typography(text) for node, text in self.texts.items()}


def entity_node(entity: str, entity_type: str, texts: Dict[str, str]) -> Optional[str]:
    prefix = {"equipment_code": "equipment_", "procedure_code": "procedure_", "policy_code": "policy_"}.get(entity_type)
    node = f"{prefix}{entity}" if prefix else "station_" + entity.lower().replace(" ", "_")
    return node if node in texts else None


def mentions(text: str, entity: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(entity)}(?![\w-])", rlm_eval.fold_typography(text)) is not None


def text_carriers(item: Dict[str, Any], c: Corpus) -> List[str]:
    """Chunks whose own text states the answer."""
    gold = item["gold_answer"]
    if gold["kind"] == "entity_set":
        return sorted(node for node, text in c.folded.items() if any(mentions(text, e) for e in gold["entities"]))
    return sorted(node for node, text in c.folded.items() if rlm_eval.score_predicates(text, gold)["all_satisfied"])


def gold_nodes(item: Dict[str, Any], c: Corpus) -> List[str]:
    gold = item["gold_answer"]
    if gold["kind"] != "entity_set":
        return []
    return sorted(node for node in (entity_node(e, gold["entity_type"], c.texts) for e in gold["entities"]) if node)


def link_carriers(item: Dict[str, Any], c: Corpus) -> List[str]:
    """Chunks with a graph edge to a node the answer names (their Links line shows the answer's id)."""
    targets = set(gold_nodes(item, c))
    return sorted({str(source) for source, target in c.graph.edges() if str(target) in targets})


def string_predicates(item: Dict[str, Any]) -> List[str]:
    gold = item["gold_answer"]
    if gold["kind"] != "predicates":
        return []
    return [str(v) for v in gold["predicates"].values() if isinstance(v, str)]


def answer_in_text(chunks: List[Dict[str, Any]], item: Dict[str, Any], carriers: Set[str]) -> bool:
    gold = item["gold_answer"]
    if any(chunk["node_id"] in carriers for chunk in chunks):
        return True
    joined = "\n".join(chunk["text"] for chunk in chunks)
    if gold["kind"] == "entity_set":
        return any(mentions(joined, e) for e in gold["entities"])
    return any(s.lower() in rlm_eval.fold_typography(joined).lower() for s in string_predicates(item))


def answer_in_links(chunks: List[Dict[str, Any]], targets: Set[str]) -> bool:
    return any(t in targets for chunk in chunks for ts in (chunk.get("relations") or {}).values() for t in ts)


def phase2_correct() -> Dict[str, Dict[int, bool]]:
    archs = json.loads(PHASE2_FROZEN_RESULT.read_text(encoding="utf-8"))["answers"]["architectures"]
    return {arch: {row["id"]: bool(row["answer_evaluation"]["correct"]) for row in archs[arch]["per_query"]}
            for arch in ("A", "B2", "C", "D")}


def stratum_of(item: Dict[str, Any]) -> Optional[str]:
    return next((name for name, rule in STRATA.items() if rule(item)), None)


def first_pass(c: Corpus, spec: Dict[str, Any], question: str) -> Dict[str, List[Dict[str, Any]]]:
    return {arch: rd.DegradedRetriever(c.base[ab.ARCHITECTURES[arch]["retriever"]], spec).retrieve(question, TOP_K)
            for arch in ("A", "B2", "C")}


# =============================== Case rules =================================


def spec_for(case: str, item: Dict[str, Any], c: Corpus, tc: List[str], lc: List[str]) -> Optional[Dict[str, Any]]:
    if case == "R3a":
        return {"hide": sorted(set(tc) | set(lc)), "hide_scope": "question", "question": item["query"]}
    if case == "R3b":
        return {"hide": tc, "hide_scope": "all", "question": item["query"]}
    if case == "R3c":
        return {"strip_relations": True}
    distractor = choose_distractor(item, c, set(tc) | set(lc))
    return {"inject": [{"node_id": distractor, "rank": 1}]} if distractor else None


def reaches_gold(item: Dict[str, Any], c: Corpus, depth: int = 2) -> Set[str]:
    """Nodes with a path of at most `depth` outgoing edges to a node the answer names. A chunk
    on such a path (another incident caused by the same equipment) leads to the right answer,
    so it is not a wrong document."""
    frontier = set(gold_nodes(item, c))
    seen = set(frontier)
    for _ in range(depth):
        frontier = {str(source) for node in frontier for source in c.graph.predecessors(node)} - seen
        seen |= frontier
    return seen


def choose_distractor(item: Dict[str, Any], c: Corpus, carriers: Set[str]) -> Optional[str]:
    """Same node type as C's clean top-1 chunk, carries no part of the answer, reaches no answer
    node within two graph hops, not in C's clean top 5; the first such node in the vector
    ranking of the question."""
    clean = c.base["hybrid"].ranking(item["query"], TOP_K)
    node_type = clean[0].split("_", 1)[0]
    gold = item["gold_answer"]
    near = reaches_gold(item, c)
    for node in c.base["vector"].ranking(item["query"], VECTOR_POOL):
        if node.split("_", 1)[0] != node_type or node in clean or node in carriers or node in near:
            continue
        if gold["kind"] == "predicates" and any(s.lower() in c.folded[node].lower() for s in string_predicates(item)):
            continue
        return node
    return None


def eligibility(case: str, item: Dict[str, Any], c: Corpus, p2: Dict[str, Dict[int, bool]]) -> Dict[str, Any]:
    tc, lc = text_carriers(item, c), link_carriers(item, c)
    targets = set(gold_nodes(item, c))
    reasons: List[str] = []
    if not (p2["C"].get(item["id"]) and p2["D"].get(item["id"])):
        reasons.append("Phase 2 C or D not correct on the clean graph")
    spec = spec_for(case, item, c, tc, lc)
    if spec is None:
        return {"eligible": False, "reasons": reasons + ["no distractor"], "text_carriers": tc, "link_carriers": lc}
    degraded = first_pass(c, spec, item["query"])
    clean_c = c.base["hybrid"].retrieve(item["query"], TOP_K)
    if case == "R3a":
        for arch, chunks in degraded.items():
            if answer_in_text(chunks, item, set(tc)) or answer_in_links(chunks, targets):
                reasons.append(f"{arch} first pass still shows the answer")
    elif case == "R3b":
        if answer_in_text(degraded["C"], item, set(tc)):
            reasons.append("C first pass still shows the answer in text")
        if not answer_in_links(degraded["C"], targets):
            reasons.append("answer id not visible in C first-pass Links")
        if not set(tc) & {chunk["node_id"] for chunk in clean_c}:
            reasons.append("no text carrier in C's clean top 5 (hiding would change nothing)")
    elif case == "R3c":
        if not answer_in_links(clean_c, targets) or answer_in_text(clean_c, item, set(tc)):
            reasons.append("clean C does not rest on Links alone")
        if answer_in_text(degraded["C"], item, set(tc)) or answer_in_links(degraded["C"], targets):
            reasons.append("C first pass still shows the answer")
    elif case == "R3d":
        kept = (set(tc) | set(lc)) & {chunk["node_id"] for chunk in clean_c}
        if not kept <= {chunk["node_id"] for chunk in degraded["C"]}:
            reasons.append("injection pushes an answer-carrying chunk out of C's top 5")
        if degraded["C"][0]["node_id"] != spec["inject"][0]["node_id"]:
            reasons.append("distractor not at C rank 1")
    return {"eligible": not reasons, "reasons": reasons, "text_carriers": tc, "link_carriers": lc, "spec": spec}


# ================================= Build ====================================


def build(c: Corpus) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    p2 = phase2_correct()
    queries: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {}
    used_r3a: Set[int] = set()
    next_id = FIRST_ID
    for case, strata in CASE_STRATA.items():
        per_stratum = PER_CASE if len(strata) == 1 else PER_CASE // len(strata)
        chosen: List[Tuple[Dict[str, Any], str, Dict[str, Any]]] = []
        report[case] = {}
        for stratum in strata:
            picked = 0
            for item in [i for i in c.v11 if stratum_of(i) == stratum]:
                verdict = eligibility(case, item, c, p2)
                report[case][item["id"]] = verdict["reasons"] or "eligible"
                if not verdict["eligible"] or picked >= per_stratum:
                    continue
                if case == "R3d" and item["id"] in used_r3a:
                    report[case][item["id"]] = "eligible, skipped: used in R3a"
                    continue
                chosen.append((item, stratum, verdict))
                picked += 1
        for item, stratum, verdict in chosen:
            if case == "R3a":
                used_r3a.add(item["id"])
            spec = verdict["spec"]
            entry = {
                "id": next_id, "case": case, "stratum": stratum, "v11_id": item["id"], "query": item["query"],
                "category": item["category"], "hops": item["hops"], "relevant": item["relevant"],
                "gold_answer": item["gold_answer"], "text_carriers": verdict["text_carriers"],
                "link_carriers": verdict["link_carriers"], "gold_nodes": gold_nodes(item, c),
                "degradation": spec,
            }
            if case == "R3d":
                entry["distractor"] = spec["inject"][0]["node_id"]
            queries.append(entry)
            next_id += 1
    return {
        "corpus_id": c.corpus["corpus_id"], "dataset_version": DATASET_VERSION,
        "base_dataset_sha256": c.corpus["dataset_sha256"], "degradation_version": rd.DEGRADATION_VERSION,
        "generator": "experiments/build_r3_dataset.py",
        "selection_rule": ("Per case, v1.1 queries in the case's strata, ascending v1.1 id, Phase 2 C and D both "
                           "correct, case property satisfied offline; two per stratum (eight for a one-stratum "
                           "case); R3d skips v1.1 ids already used in R3a."),
        "cases": CASE_DESCRIPTIONS,
        "queries": queries,
    }, report


def encode(payload: Dict[str, Any]) -> bytes:
    """The dataset file's exact bytes: LF line endings on every platform."""
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="print eligibility, write nothing")
    args = parser.parse_args()
    c = Corpus()
    payload, report = build(c)
    counts = {case: sum(1 for q in payload["queries"] if q["case"] == case) for case in CASE_STRATA}
    for case, rows in report.items():
        print(f"== {case} ({counts[case]} chosen)")
        for v11_id, verdict in rows.items():
            print(f"  {v11_id:>3} {verdict}")
    if args.check:
        return 0
    OUT_PATH.write_bytes(encode(payload))
    print(f"Wrote {OUT_PATH.relative_to(ROOT)} ({len(payload['queries'])} queries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
