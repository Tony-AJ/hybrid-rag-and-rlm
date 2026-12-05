"""Conflicting-evidence check cf-1.1 (port of `rlm/conflict_v11.py` with cf-1.0's readers).

cf-1.0 flagged 13 correct recorded answers in the first R7 offline replay. Two causes:

* one document giving two values of one unit for different attributes
  ("Headways are 5 minutes in the morning peak and 9 minutes in the evening");
* two documents using one unit for different attributes
  ("On battery it runs for 75 minutes" vs "The test takes about 35 minutes").

cf-1.1 keeps cf-1.0's reading of quantities and anchor sentences, and adds:

1. Statements are clauses (a sentence split at commas, semicolons and "and"), so each
   quantity carries the few words that say what it measures (its cue words).
2. A document that gives more than one value for a unit is describing several
   attributes and is left out for that unit.
3. Two values conflict only if they come from different documents and their clauses
   share a cue word, or one of the clauses has no cue word at all (a bare statement
   such as "Alder Vale has 3 platforms.").
4. One of the conflicting values must be a value the answer states.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

from app.reasoning.checks import relver as v10

CF_VERSION = "cf-1.1"
CLAUSE = re.compile(r",|;|\band\b|\bwhile\b|\bafter\b")
WORD = re.compile(r"[a-z][a-z-]{3,}")
STOPWORDS = {
    "about",
    "above",
    "after",
    "also",
    "been",
    "being",
    "each",
    "every",
    "from",
    "have",
    "having",
    "into",
    "its",
    "more",
    "most",
    "must",
    "once",
    "only",
    "other",
    "over",
    "same",
    "than",
    "that",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "under",
    "until",
    "very",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "within",
    "would",
    "your",
    "entry",
    "edition",
}
QUANTITY = re.compile(r"(?<![\w./-])(\d+(?:\.\d+)?)(?:\s+|-)([a-z]{3,})\b", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?])\s+")
ABSTAIN = "INSUFFICIENT EVIDENCE"


def unit_key(word: str) -> str:
    word = word.lower()
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def quantities(text: str) -> List[Tuple[float, str]]:
    return [(float(n), unit_key(u)) for n, u in QUANTITY.findall(v10.normalise(text or ""))]


def cues(clause: str, unit: str, label_words: Set[str]) -> Set[str]:
    words = set(WORD.findall(clause.lower()))
    return {w for w in words if w not in STOPWORDS and unit_key(w) != unit and w not in label_words}


def statements(text: str, anchors: Set[str], registry: Any, units: Set[str], label_words: Set[str]):
    """(unit, value, cue words) for the clauses of a chunk that are about an anchor."""
    sentences = SENTENCE.split(text or "")
    about_anchor = bool(sentences) and bool(registry.mentions(sentences[0]) & anchors)
    found: List[Tuple[str, float, Set[str]]] = []
    for sentence in sentences:
        if not about_anchor and not (registry.mentions(sentence) & anchors):
            continue
        for clause in CLAUSE.split(v10.normalise(sentence)):
            for value, unit in quantities(clause):
                if unit in units:
                    found.append((unit, value, cues(clause, unit, label_words)))
    return found


def compatible(a: Set[str], b: Set[str]) -> bool:
    return not a or not b or bool(a & b)


def check(answer: str, question: str, prompts: List[str], registry: Any) -> Dict[str, Any]:
    base = {"cf_version": CF_VERSION, "final_answer": answer}
    if ABSTAIN in v10.normalise(answer).upper():
        return {**base, "decision": "keep", "reason": "answer_abstains"}
    stated = quantities(answer)
    anchors = registry.mentions(question)
    if not stated or not anchors:
        return {**base, "decision": "keep", "reason": "no_quantity_or_anchor"}
    units = {u for _, u in stated}
    answer_values = {u: {v for v, uu in stated if uu == u} for u in units}
    label_words = {w for a in anchors for w in WORD.findall((registry.labels.get(a) or "").lower())}

    texts: Dict[str, str] = v10.parse_prompts(prompts)["texts"]
    per_doc: Dict[str, Dict[str, List[Tuple[float, Set[str]]]]] = {u: {} for u in units}
    for node_id, text in texts.items():
        for unit, value, cue in statements(text, anchors, registry, units, label_words):
            per_doc[unit].setdefault(node_id, []).append((value, cue))

    conflicts: Dict[str, Dict[float, List[str]]] = {}
    for unit, docs in per_doc.items():
        single = {
            n: (s[0][0], set().union(*(c for _, c in s))) for n, s in docs.items() if len({v for v, _ in s}) == 1
        }  # rule 2
        nodes = sorted(single)
        for i, a in enumerate(nodes):
            for b in nodes[i + 1 :]:
                (va, ca), (vb, cb) = single[a], single[b]
                if va == vb or not compatible(ca, cb):
                    continue
                if not ({va, vb} & answer_values[unit]):
                    continue
                by_value = conflicts.setdefault(unit, {})
                for node, value in ((a, va), (b, vb)):
                    if node not in by_value.setdefault(value, []):
                        by_value[value].append(node)
    if not conflicts:
        return {**base, "decision": "keep", "reason": "no_conflicting_quantity"}
    parts = []
    for unit, by_value in sorted(conflicts.items()):
        parts.append(
            "; ".join(
                f"{', '.join(sorted(nodes))} states {value:g} {unit}" for value, nodes in sorted(by_value.items())
            )
        )
    final = (
        "CONFLICTING EVIDENCE: the documents disagree. "
        + " | ".join(parts)
        + ". Check which source is current before relying on either value."
    )
    return {
        **base,
        "decision": "flag",
        "reason": "different_documents_same_attribute",
        "final_answer": final,
        "conflicts": {u: {f"{v:g}": n for v, n in bv.items()} for u, bv in conflicts.items()},
    }
