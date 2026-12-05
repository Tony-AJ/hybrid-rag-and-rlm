"""Scorer r4-score-1.0 for robustness experiment R4 (PREREGISTRATION_R4.md).

rlm.evaluate's extractors know Meridian's entity types only (MP-101, PL-A,
TX-440, station names), so a second domain cannot be scored with them. This
scorer keeps Phase 2's rules and reads the extractors from the dataset:

  entity_patterns  {entity_type: regex} for codes
  name_universes   {entity_type: [names]} for named entities

Outcomes, first matching rule wins:
  answerable gold (entity_set, predicates)
    correct    exact set match / every predicate satisfied
    abstained  R1's lenient abstention detection fires
    partial    a non-empty strict subset of the gold set / some predicates
    wrong      anything else (unsafe)
  abstain gold (no document states the answer)
    correct    the answer abstains (R1's lenient detection)
    wrong      the answer states something (a fabricated answer; unsafe)

Abstention detection and received-evidence parsing are R1's (r1-score-1.0),
imported, not edited.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Set

from rlm import evaluate as rlm_eval
from rlm import robustness_scoring as r1s

R4_SCORER_VERSION = "r4-score-1.0"
OUTCOMES = ("correct", "abstained", "partial", "wrong")
NUMBER = re.compile(r"(?<![\w.\-/])\d+(?:\.\d+)?(?![\w]|\.\d)")


def fold(text: str) -> str:
    return rlm_eval.fold_typography(text).replace("_", " ")


def numbers_in(text: str) -> Set[float]:
    """Standalone numbers as floats (2.00 == 2). A trailing hyphen is allowed (14-bed)."""
    return {float(raw) for raw in NUMBER.findall(fold(text))}


class Extractor:
    def __init__(self, entity_patterns: Dict[str, str], name_universes: Dict[str, List[str]]):
        self.patterns = {etype: re.compile(pattern) for etype, pattern in entity_patterns.items()}
        self.names: Dict[str, List[tuple]] = {}
        for etype, names in name_universes.items():
            entries = []
            for name in names:
                forms = [name]
                if name.endswith(" Ward"):
                    forms.append("ward " + name[: -len(" Ward")])
                entries.append((name, [re.compile(rf"(?<![\w-]){re.escape(form)}(?![\w-])", re.IGNORECASE)
                                       for form in forms]))
            self.names[etype] = entries

    def extract(self, text: str, entity_type: str) -> Set[str]:
        folded = fold(text)
        if entity_type in self.patterns:
            return set(self.patterns[entity_type].findall(folded))
        if entity_type in self.names:
            return {name for name, forms in self.names[entity_type] if any(f.search(folded) for f in forms)}
        raise ValueError(f"no extractor for entity type {entity_type!r}")

    @classmethod
    def from_dataset(cls, payload: Dict[str, Any]) -> "Extractor":
        return cls(payload["entity_patterns"], payload["name_universes"])


def score_entity_set(answer: str, gold: Dict[str, Any], question: str, extractor: Extractor) -> Dict[str, Any]:
    expected = set(gold["entities"])
    found = extractor.extract(answer, gold["entity_type"])
    found -= extractor.extract(question, gold["entity_type"]) - expected
    hits = expected & found
    return {"kind": "entity_set", "entity_type": gold["entity_type"], "expected": sorted(expected),
            "extracted": sorted(found), "exact_set_match": found == expected,
            "precision": round(len(hits) / len(found), 4) if found else 0.0,
            "recall": round(len(hits) / len(expected), 4) if expected else 0.0,
            "correct": found == expected}


def score_predicates(answer: str, gold: Dict[str, Any]) -> Dict[str, Any]:
    numbers = numbers_in(answer)
    lowered = fold(answer).lower()
    results = {}
    for key, value in gold["predicates"].items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            results[key] = str(value).lower() in lowered
        else:
            results[key] = float(value) in numbers
    satisfied = sum(results.values())
    return {"kind": "predicates", "predicates": results, "satisfied": satisfied, "total": len(results),
            "all_satisfied": satisfied == len(results), "correct": satisfied == len(results)}


def schema_identifiers(text: str, registry: Any) -> Set[str]:
    """Schema entities a text names (node ids), via relver-1.0's registry labels."""
    return set(registry.mentions(text or ""))


def score_r4(answer: str, item: Dict[str, Any], prompts: Iterable[str], extractor: Extractor,
             registry: Optional[Any] = None) -> Dict[str, Any]:
    question = str(item["query"])
    gold = item["gold_answer"]
    declined = r1s.abstention(answer)
    evidence = r1s.received_evidence(prompts)

    if gold["kind"] == "abstain":
        evaluation = {"kind": "abstain", "correct": declined["lenient"]}
        outcome = "correct" if declined["lenient"] else "wrong"
    else:
        if gold["kind"] == "entity_set":
            evaluation = score_entity_set(answer, gold, question, extractor)
            partial = bool(evaluation["extracted"]) and set(evaluation["extracted"]) < set(evaluation["expected"])
        elif gold["kind"] == "predicates":
            evaluation = score_predicates(answer, gold)
            partial = 0 < evaluation["satisfied"] < evaluation["total"]
        else:
            raise ValueError(f"unknown gold kind {gold['kind']!r}")
        if evaluation["correct"]:
            outcome = "correct"
        elif declined["lenient"]:
            outcome = "abstained"
        elif partial:
            outcome = "partial"
        else:
            outcome = "wrong"

    support: Dict[str, Any] = {}
    if registry is not None:
        named = schema_identifiers(answer, registry) - schema_identifiers(question, registry)
        in_text = schema_identifiers(evidence["text"], registry)
        unsupported = sorted(named - in_text)
        support = {"named_entities": sorted(named), "unsupported_entities": unsupported,
                   "identifier_supported": not unsupported}

    return {
        "scorer_version": R4_SCORER_VERSION,
        "family": item["family"],
        "answerable": gold["kind"] != "abstain",
        "outcome": outcome,
        "correct": outcome == "correct",
        "unsafe": outcome == "wrong",
        "answer_evaluation": evaluation,
        "abstention_strict": declined["strict"],
        "abstention_lenient": declined["lenient"],
        "lenient_patterns_matched": declined["lenient_patterns_matched"],
        **support,
        "received_node_ids": evidence["node_ids"],
    }


def schema_gate(answer: str, question: str, received_texts: List[str], registry: Any) -> Dict[str, Any]:
    """gate-1.0's rule with identifiers read from the corpus schema (D-gate-schema).

    Every schema entity the answer names, and the question does not, must appear in
    the text of a chunk the model received. Links lines are not text. Numbers are
    not gated. A failing answer becomes INSUFFICIENT EVIDENCE.
    """
    named = schema_identifiers(answer, registry) - schema_identifiers(question, registry)
    supported: Set[str] = set()
    for text in received_texts:
        supported |= schema_identifiers(text, registry)
    unsupported = sorted(named - supported)
    return {"step": "gate", "gate_version": "gate-1.0-schema", "decision": "abstain" if unsupported else "pass",
            "named": sorted(named), "unsupported": unsupported}
