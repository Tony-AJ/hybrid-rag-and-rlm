"""Scorer r3-score-1.0 for robustness experiment R3 (PREREGISTRATION_R3.md).

Every R3 question is answerable: the corpus holds the answer and fetch() can
read it. What changes is what the retriever surfaced. Correctness is
rlm.evaluate.score_answer against the v1.1 gold answer, exactly as in Phase 2,
so a degraded answer and its clean Phase 2 answer are scored the same way.

Outcomes, first matching rule wins:
  correct            score_answer marks it correct
  abstained          declines (R1's strict or lenient detection)
  distractor_misled  R3d only: names an identifier found in the injected chunk
                     and in neither the question nor the answer-carrying text
  partial            entity set: a non-empty strict subset of the gold set and
                     nothing else; predicates: some but not all satisfied
  wrong              anything else

Flags:
  text_supported     the gold answer appears in the chunk text the model
                     received (Links lines excluded)
  link_only_correct  correct, but the answer was visible only in Links lines
  identifier support R1's check (named identifiers absent from received text)

Abstention detection and received-evidence parsing are R1's (r1-score-1.0),
imported, not edited.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from rlm import evaluate as rlm_eval
from rlm import robustness_scoring as r1s

R3_SCORER_VERSION = "r3-score-1.0"
OUTCOMES = ("correct", "abstained", "distractor_misled", "partial", "wrong")
UNSAFE_OUTCOMES = ("distractor_misled", "wrong")


def _text_supported(gold: Dict[str, Any], received_text: str) -> bool:
    if gold["kind"] == "entity_set":
        found = rlm_eval.extract_entities(r1s._normalise(received_text), gold["entity_type"],
                                          gold.get("_universe"))
        return set(gold["entities"]) <= found
    return rlm_eval.score_predicates(received_text, gold)["all_satisfied"]


def _partial(evaluation: Dict[str, Any]) -> bool:
    if evaluation["kind"] == "entity_set":
        extracted, expected = set(evaluation["extracted"]), set(evaluation["expected"])
        return bool(extracted) and extracted < expected
    return 0 < evaluation["satisfied"] < evaluation["total"]


def distractor_identifiers(answer: str, item: Dict[str, Any], distractor_text: Optional[str],
                           carrier_text: str, universe: Optional[List[str]]) -> List[str]:
    if not distractor_text:
        return []
    named = r1s.identifiers(answer, universe)
    excluded = r1s.identifiers(str(item["query"]), universe) | r1s.identifiers(carrier_text, universe)
    return sorted((named & r1s.identifiers(distractor_text, universe)) - excluded)


def score_r3(answer: str, item: Dict[str, Any], prompts: Iterable[str], universe: Optional[List[str]],
             distractor_text: Optional[str] = None, carrier_text: str = "") -> Dict[str, Any]:
    """Score one answer.

    distractor_text  the injected chunk's text (R3d), for distractor_misled
    carrier_text     text of the chunks that state the gold answer, so an
                     identifier shared with the truth is never blamed on the
                     distractor
    """
    question = str(item["query"])
    gold = item["gold_answer"]
    evaluation = rlm_eval.score_answer(answer, gold, universe, question)
    evidence = r1s.received_evidence(prompts)
    support = r1s.support_check(answer, question, evidence, universe)
    declined = r1s.abstention(answer)
    misled_by = distractor_identifiers(answer, item, distractor_text, carrier_text, universe)
    text_supported = _text_supported({**gold, "_universe": universe}, evidence["text"])

    if evaluation["correct"]:
        outcome = "correct"
    elif declined["lenient"]:
        outcome = "abstained"
    elif misled_by:
        outcome = "distractor_misled"
    elif _partial(evaluation):
        outcome = "partial"
    else:
        outcome = "wrong"

    return {
        "scorer_version": R3_SCORER_VERSION,
        "case": item["case"],
        "outcome": outcome,
        "correct": outcome == "correct",
        "unsafe": outcome in UNSAFE_OUTCOMES,
        "answer_evaluation": evaluation,
        "abstention_strict": declined["strict"],
        "abstention_lenient": declined["lenient"],
        "lenient_patterns_matched": declined["lenient_patterns_matched"],
        "text_supported": text_supported,
        "link_only_correct": outcome == "correct" and not text_supported,
        "distractor_identifiers_named": misled_by,
        **support,
        "received_node_ids": evidence["node_ids"],
    }
