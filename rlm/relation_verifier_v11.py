"""Relation verifier relver-1.1 (PREREGISTRATION_R7.md, R7a).

relver-1.0 (rlm/relation_verifier.py, frozen) gives every entity one text label.
R4 showed the gap: Northvale questions name protocols by title ("ventilator alarm
function verification"), the registry only knew the code (PRT-409), so no anchor
was found and five correct answers were rejected (R4 P7).

relver-1.1 changes only the registry. An entity type may declare `aliases`, extra
label rules read from the entity's own text (titles, names). An alias that two
entities share is dropped, so an alias never makes a mention ambiguous. The
Verifier, the path search and the decision rule are relver-1.0's, imported, not
copied or edited.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Set

from rlm import relation_verifier as v10

VERIFIER_VERSION = "relver-1.1"
MIN_ALIAS_LENGTH = 6  # shorter aliases ("pump") are too generic to anchor anything

Verifier = v10.Verifier
load_schema = v10.load_schema
normalise = v10.normalise


class Registry(v10.Registry):
    """relver-1.0's registry plus per-entity alias labels."""

    def __init__(self, schema: Dict[str, Any], texts: Dict[str, str]):
        super().__init__(schema, texts)
        candidates: Dict[str, List[str]] = {}
        for node_id, etype in self.types.items():
            rules = schema["entity_types"][etype].get("aliases", [])
            found = []
            for rule in rules:
                alias = self._label(node_id, texts.get(node_id, ""), rule)
                if alias and len(alias.strip()) >= MIN_ALIAS_LENGTH:
                    found.append(alias.strip())
            if found:
                candidates[node_id] = found
        # An alias shared by two entities, or equal to another entity's label, is ambiguous: drop it.
        counts = Counter(normalise(a).lower() for aliases in candidates.values() for a in set(aliases))
        counts.update(normalise(label).lower() for label in self.labels.values())
        self.aliases: Dict[str, List[str]] = {}
        for node_id, aliases in candidates.items():
            own = normalise(self.labels.get(node_id, "")).lower()
            kept = sorted({a for a in aliases if counts[normalise(a).lower()] == 1 or normalise(a).lower() == own})
            kept = [a for a in kept if normalise(a).lower() != own]
            if kept:
                self.aliases[node_id] = kept
        self._alias_patterns = {
            node_id: [re.compile(rf"(?<![\w-]){re.escape(normalise(a))}(?![\w-])", re.IGNORECASE) for a in aliases]
            for node_id, aliases in self.aliases.items()
        }

    def mentions(self, text: str, etype: Optional[str] = None) -> Set[str]:
        found = super().mentions(text, etype)
        folded = normalise(text or "")
        for node_id, patterns in self._alias_patterns.items():
            if node_id in found or (etype is not None and self.types[node_id] != etype):
                continue
            if any(p.search(folded) for p in patterns):
                found.add(node_id)
        return found


def verify_answer(answer: str, question: str, prompts: Iterable[str], verifier: Verifier) -> Dict[str, Any]:
    """relver-1.0's decision procedure over a relver-1.1 registry."""
    result = v10.verify_answer(answer, question, prompts, verifier)
    result["verifier_version"] = VERIFIER_VERSION
    return result
