"""Entity and typed-relation extraction (Stage 8 step 5).

Every chunk yields entities (with the chunks that mention them) and typed
relations, each tied to the chunk and sentence it came from. Two extractors share
one output format:

* `RuleExtractor` (`ext-rule-1.0`, default, no model call):
  - identifiers: upper-case codes with a digit (TX-440, AE-2026-016) and numbered
    references (2026/01), the tokens idx-1.1 resolves;
  - names: runs of two or more capitalised words ("Harbour Row", "Azure Line"),
    typed by their head noun when it is a known kind (line, ward, policy ...);
  - relations: two entities in one sentence joined by a short verb phrase
    ("MP-101 applies to the TX-440" -> applies_to), confidence 0.6; other pairs in
    one sentence get `co_mentioned`, confidence 0.3.
* `LLMExtractor` (`ext-llm-1.0`, `GRAPH_EXTRACTOR=llm`): asks the configured model
  for JSON entities and relations per chunk, confidence 0.8.

Verification is separate from extraction (R2': graph links must be checked against
text). `verify()` applies relver's endpoint-mention rule to every relation: both
endpoint names must occur in the evidence sentence, and the sentence must occur in
the chunk. The result (`supported` / `unsupported`) is stored next to, never
instead of, the extractor's confidence.

Mentions (entity -> chunk) are stored for every entity. For identifiers they are
the exact-identifier index R4 asked for: a code resolves to the chunks that state it.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

# The identifier patterns of idx-1.1 (rlm/id_retrieval_v11.py), copied because the application image
# carries no research code (ADR-0001); tests/test_ingestion.py asserts they stay identical.
IDENTIFIER = re.compile(
    r"(?<![A-Za-z0-9-])([A-Z][A-Z0-9]{0,5}(?:-[A-Z0-9]+)*-[0-9][A-Z0-9]*(?:-[A-Z0-9]+)*)(?![A-Za-z0-9-])"
)
REFERENCE = re.compile(r"(?<![\w/.-])(\d{2,4}/\d{1,4})(?![\w/])")
RULE_VERSION = "ext-rule-1.0"
LLM_VERSION = "ext-llm-1.0"
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
CONNECTORS = {"of", "for", "de", "la", "du", "von", "van"}
CAP_WORD = r"(?:[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*|[A-Z]{2,}(?![-\d]))"
NAME = re.compile(rf"\b{CAP_WORD}(?:\s+(?:(?:of|for|de|la|du|von|van)\s+)?{CAP_WORD})+\b")
HEAD_TYPES = {
    "line": "line",
    "station": "station",
    "ward": "ward",
    "hospital": "organisation",
    "building": "building",
    "wing": "building",
    "unit": "unit",
    "department": "department",
    "team": "team",
    "policy": "policy",
    "procedure": "procedure",
    "protocol": "protocol",
    "standard": "standard",
    "company": "organisation",
    "university": "organisation",
    "council": "organisation",
    "street": "place",
    "road": "place",
    "river": "place",
    "city": "place",
    "county": "place",
    "act": "regulation",
    "regulation": "regulation",
}
SENTENCE_STARTERS = {
    "The",
    "A",
    "An",
    "This",
    "That",
    "These",
    "Those",
    "It",
    "In",
    "On",
    "At",
    "For",
    "If",
    "When",
    "Each",
    "Every",
    "All",
    "Two",
    "Three",
    "Its",
    "Our",
    "Their",
}
AUX = r"(?:is|are|was|were|has been|have been|had been|will be|must be|can be|shall be|be)"
VERB_LINK = re.compile(
    rf"^\s*(?:,\s*)?(?:which\s+|that\s+)?(?:{AUX}\s+)?(?:(?:also|then|now|only|not)\s+)?"
    r"(?P<verb>[a-z]+(?:ed|es|s|en))(?:\s+(?P<prep>by|to|in|at|of|on|for|with|from|into|under))?"
    r"(?:\s+(?:the|a|an|its|their))?\s*$"
)
LIST_JOIN = re.compile(r"^\s*(?:,\s*(?:and|or)?|and|or)\s+(?:the\s+|a\s+|an\s+)?$")
STOP_VERBS = {"is", "was", "has", "does", "as", "its", "this", "his", "yes", "us"}


def normalise(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).replace("‐", "-").replace("‑", "-")
    text = re.sub(r"[‒-―]", "-", text)
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return re.sub(r"^(?:the|a|an)\s+", "", text)


def _type_for(name: str) -> str:
    return HEAD_TYPES.get(name.split()[-1].lower(), "name")


def _mentions(sentence: str) -> List[Tuple[int, int, str, str]]:
    """(start, end, name, type) for the entities in one sentence, left to right, no overlaps."""
    found: List[Tuple[int, int, str, str]] = []
    for match in IDENTIFIER.finditer(sentence):
        found.append((match.start(1), match.end(1), match.group(1), "identifier"))
    for match in REFERENCE.finditer(sentence):
        found.append((match.start(1), match.end(1), match.group(1), "identifier"))
    for match in NAME.finditer(sentence):
        words = match.group(0).split()
        while words and words[0] in SENTENCE_STARTERS:
            words = words[1:]
        while words and words[-1].lower() in CONNECTORS:
            words = words[:-1]
        if len(words) < 2:
            continue
        name = " ".join(words)
        start = match.start() + match.group(0).index(words[0])
        found.append((start, start + len(name), name, _type_for(name)))
    found.sort(key=lambda m: (m[0], -(m[1] - m[0])))
    out: List[Tuple[int, int, str, str]] = []
    for m in found:
        if out and m[0] < out[-1][1]:
            continue
        out.append(m)
    return out


def _label(between: str) -> Optional[str]:
    match = VERB_LINK.match(between)
    if not match or match.group("verb") in STOP_VERBS:
        return None
    verb = match.group("verb")
    return f"{verb}_{match.group('prep')}" if match.group("prep") else verb


class Extraction:
    """Accumulates one document's entities and relations."""

    def __init__(self, extractor: str):
        self.extractor = extractor
        self.entities: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.relations: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    def entity(self, name: str, etype: str, chunk_id: str) -> Dict[str, Any]:
        key = (etype, normalise(name))
        ent = self.entities.setdefault(key, {"type": etype, "name": name, "normalized": key[1], "chunks": []})
        if chunk_id not in ent["chunks"]:
            ent["chunks"].append(chunk_id)
        return ent

    def relation(
        self,
        subject: Dict[str, Any],
        relation: str,
        obj: Dict[str, Any],
        chunk_id: str,
        evidence: str,
        confidence: float,
    ) -> None:
        if (subject["type"], subject["normalized"]) == (obj["type"], obj["normalized"]):
            return
        key = (f"{subject['type']}:{subject['normalized']}", relation, f"{obj['type']}:{obj['normalized']}", chunk_id)
        current = self.relations.get(key)
        if current is None or confidence > current["confidence"]:
            self.relations[key] = {
                "subject": subject,
                "relation": relation,
                "object": obj,
                "chunk_id": chunk_id,
                "evidence": evidence[:500],
                "confidence": confidence,
                "extractor": self.extractor,
                "verification": "pending",
            }

    def result(self) -> Dict[str, Any]:
        return {
            "entities": list(self.entities.values()),
            "relations": list(self.relations.values()),
            "extractor": self.extractor,
        }


class RuleExtractor:
    version = RULE_VERSION

    def extract(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        ex = Extraction(self.version)
        for chunk in chunks:
            for sentence in SENTENCE.split(chunk["text"]):
                mentions = _mentions(sentence)
                ents = [ex.entity(name, etype, chunk["id"]) for _, _, name, etype in mentions]
                for i in range(len(mentions)):
                    carried: Optional[str] = None
                    for j in range(i + 1, len(mentions)):
                        between = sentence[mentions[i][1] : mentions[j][0]]
                        if j == i + 1:
                            label = carried = _label(between)
                        elif carried and LIST_JOIN.match(sentence[mentions[j - 1][1] : mentions[j][0]]):
                            label = carried  # "serves Harbour Row and Alder Vale": the verb covers the list
                        else:
                            label = carried = None
                        if label:
                            ex.relation(ents[i], label, ents[j], chunk["id"], sentence, 0.6)
                        elif len(between) <= 200:
                            a, b = sorted([ents[i], ents[j]], key=lambda e: (e["type"], e["normalized"]))
                            ex.relation(a, "co_mentioned", b, chunk["id"], sentence, 0.3)
        return ex.result()


LLM_PROMPT = """Extract the named entities and the relations between them from the text.
Return only JSON: {{"entities": [{{"name": "...", "type": "..."}}],
"relations": [{{"subject": "...", "relation": "...", "object": "...", "evidence": "<the sentence>"}}]}}
Use snake_case relation names (applies_to, located_in, part_of). Only state what the text states.

Text:
{text}
"""


class LLMExtractor:
    version = LLM_VERSION

    def __init__(self, provider: Any):
        self.provider = provider

    @staticmethod
    def parse(raw: str) -> Dict[str, Any]:
        match = re.search(r"\{.*\}", raw or "", re.DOTALL)
        if not match:
            return {"entities": [], "relations": []}
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"entities": [], "relations": []}
        return {
            "entities": [e for e in data.get("entities", []) if isinstance(e, dict) and e.get("name")],
            "relations": [
                r
                for r in data.get("relations", [])
                if isinstance(r, dict) and r.get("subject") and r.get("object") and r.get("relation")
            ],
        }

    def extract(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        ex = Extraction(self.version)
        for chunk in chunks:
            result = self.provider.generate(LLM_PROMPT.format(text=chunk["text"]))
            data = self.parse(getattr(result, "text", result))
            types = {
                normalise(e["name"]): re.sub(r"\W+", "_", str(e.get("type") or "name").lower()).strip("_")
                for e in data["entities"]
            }
            for e in data["entities"]:
                ex.entity(e["name"], types[normalise(e["name"])] or "name", chunk["id"])
            for r in data["relations"]:
                subject = ex.entity(r["subject"], types.get(normalise(r["subject"]), "name"), chunk["id"])
                obj = ex.entity(r["object"], types.get(normalise(r["object"]), "name"), chunk["id"])
                relation = re.sub(r"\W+", "_", str(r["relation"]).lower()).strip("_")[:60] or "related_to"
                ex.relation(subject, relation, obj, chunk["id"], str(r.get("evidence") or ""), 0.8)
        return ex.result()


def verify(extraction: Dict[str, Any], chunks: List[Dict[str, Any]]) -> Dict[str, int]:
    """relver's endpoint-mention rule, per relation, against its own chunk."""
    text_of = {c["id"]: normalise(c["text"]) for c in chunks}
    counts = {"supported": 0, "unsupported": 0}
    for rel in extraction["relations"]:
        chunk_text = text_of.get(rel["chunk_id"], "")
        evidence = normalise(rel["evidence"]) or chunk_text
        ok = (
            evidence in chunk_text
            and rel["subject"]["normalized"] in evidence
            and rel["object"]["normalized"] in evidence
        )
        rel["verification"] = "supported" if ok else "unsupported"
        counts[rel["verification"]] += 1
    # Entities only an unsupported relation introduced are not mentioned by the text.
    for ent in extraction["entities"]:
        ent["chunks"] = [c for c in ent["chunks"] if ent["normalized"] in text_of.get(c, "")]
    return counts
