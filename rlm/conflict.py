"""Conflicting-evidence check cf-1.0 (PREREGISTRATION_R7.md, R7d).

R6 left conflicting documents untested. When two documents state different
values for the same fact, a single-value answer hides the disagreement.

cf-1.0 runs after the answer, with no model call:

1. Quantities are read from the answer as (number, unit word) pairs: "3 platforms",
   "every 90 days", "11 minutes", "14-bed".
2. The received evidence (the chunk texts in the prompts, Links excluded) is read.
   A chunk whose first sentence names an entity the question names (relver-1.1
   registry) is about that entity, and all its sentences are read. In other chunks,
   only the sentences that name such an entity are read.
3. If such a sentence gives the same unit with a different number, the evidence
   conflicts. The answer is replaced by a statement of the conflict that cites both
   chunks.

Numbers without a unit word, and units the answer does not use, are ignored.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from rlm import relation_verifier as v10

CF_VERSION = "cf-1.0"
QUANTITY = re.compile(r"(?<![\w./-])(\d+(?:\.\d+)?)(?:\s+|-)([a-z]{3,})\b", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?])\s+")
ABSTAIN = "INSUFFICIENT EVIDENCE"


def unit_key(word: str) -> str:
    word = word.lower()
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def quantities(text: str) -> List[Tuple[float, str]]:
    return [(float(n), unit_key(u)) for n, u in QUANTITY.findall(v10.normalise(text or ""))]


def check(answer: str, question: str, prompts: List[str], registry: Any) -> Dict[str, Any]:
    base = {"cf_version": CF_VERSION, "final_answer": answer}
    if ABSTAIN in v10.normalise(answer).upper():
        return {**base, "decision": "keep", "reason": "answer_abstains"}
    stated = quantities(answer)
    anchors = registry.mentions(question)
    if not stated or not anchors:
        return {**base, "decision": "keep", "reason": "no_quantity_or_anchor"}
    units = {u for _, u in stated}
    values = {u: {v for v, uu in stated if uu == u} for u in units}

    texts: Dict[str, str] = v10.parse_prompts(prompts)["texts"]  # node id -> chunk text, links excluded
    seen: Dict[str, Dict[float, List[str]]] = {u: {} for u in units}
    for node_id, text in texts.items():
        sentences = SENTENCE.split(text or "")
        about_anchor = bool(sentences) and bool(registry.mentions(sentences[0]) & anchors)
        for sentence in sentences:
            if not about_anchor and not (registry.mentions(sentence) & anchors):
                continue
            for value, unit in quantities(sentence):
                if unit in units:
                    seen[unit].setdefault(value, [])
                    if node_id not in seen[unit][value]:
                        seen[unit][value].append(node_id)

    conflicts = {u: by_value for u, by_value in seen.items()
                 if len(by_value) > 1 and set(by_value) & values[u]}
    if not conflicts:
        return {**base, "decision": "keep", "reason": "no_conflicting_quantity"}
    parts = []
    for unit, by_value in sorted(conflicts.items()):
        claims = "; ".join(f"{', '.join(sorted(nodes))} states {value:g} {unit}"
                           for value, nodes in sorted(by_value.items()))
        parts.append(claims)
    final = ("CONFLICTING EVIDENCE: the documents disagree. " + " | ".join(parts) +
             ". Check which source is current before relying on either value.")
    return {**base, "decision": "flag", "reason": "same_unit_different_values", "final_answer": final,
            "conflicts": {u: {f"{v:g}": n for v, n in bv.items()} for u, bv in conflicts.items()}}
