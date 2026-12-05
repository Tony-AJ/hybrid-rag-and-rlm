"""Evidence gate gate-1.0-schema (port of `rlm/robustness_scoring_r4.schema_gate`, R4/R6).

Every registry entity the answer names, and the question does not, must appear in
the text of a chunk the model received. `Links:` lines are not text, and neither
are the question, the template or a draft answer repeated in a grounding prompt.
Numbers are not gated. A failing answer becomes INSUFFICIENT EVIDENCE.

The Meridian-only gate-1.0 (station names from a hard-coded entity list) is not
ported: the schema gate is the corpus-independent rule R4 validated, and it is the
one a knowledge base can use.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Set

GATE_VERSION = "gate-1.0-schema"
_EVIDENCE_LINE = re.compile(r"^\[\d+\] \(([^)]+)\) (.*)$")


def received_evidence(prompts: Iterable[str]) -> Dict[str, Any]:
    """Chunk text and Links the model was given (evidence lines only)."""
    texts: List[str] = []
    links: List[str] = []
    node_ids: Set[str] = set()
    for prompt in prompts:
        for line in prompt.splitlines():
            match = _EVIDENCE_LINE.match(line.strip())
            if not match:
                continue
            node_ids.add(match.group(1))
            body, _, link_part = match.group(2).partition(" Links: ")
            texts.append(body)
            if link_part:
                links.append(link_part)
    return {"text": "\n".join(texts), "links": "\n".join(links), "node_ids": sorted(node_ids)}


def schema_gate(answer: str, question: str, received_texts: List[str], registry: Any) -> Dict[str, Any]:
    named = set(registry.mentions(answer or "")) - set(registry.mentions(question or ""))
    supported: Set[str] = set()
    for text in received_texts:
        supported |= set(registry.mentions(text or ""))
    unsupported = sorted(named - supported)
    return {
        "step": "gate",
        "gate_version": GATE_VERSION,
        "decision": "abstain" if unsupported else "pass",
        "named": sorted(named),
        "unsupported": unsupported,
    }


def gate(answer: str, question: str, prompts: Iterable[str], registry: Any) -> Dict[str, Any]:
    received = received_evidence(prompts)["text"].split("\n")
    return schema_gate(answer, question, received, registry)
