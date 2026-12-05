"""Exact-identifier retrieval idx-1.1 (PREREGISTRATION_R8.md).

R7 H5 was not met: for "For how many minutes were trains held in service incident
2026/01?" D retrieved the contradicting register entries but not the incident
document, so it reported one value without knowing a second existed. idx-1.0 only
recognises upper-case codes (TX-440, AE-2026-016); "2026/01" is a numbered reference.

idx-1.1 = idx-1.0 plus numbered references: two digit groups joined by a slash
(2026/01). A reference's defining node is the node whose id ends with it written
with "_" for "/" (incident_2026_01), else the earliest statement within 80 chars,
as in idx-1.0. Upper-case codes and the minimal-change retrieval rule are unchanged.
"""

from __future__ import annotations

import re
from typing import Dict, List

from rlm import id_retrieval as v10

IDX_VERSION = "idx-1.1"
REFERENCE = re.compile(r"(?<![\w/.-])(\d{2,4}/\d{1,4})(?![\w/])")
DEFINING_WINDOW = v10.DEFINING_WINDOW
IdBoostRetriever = v10.IdBoostRetriever


def identifiers(text: str) -> List[str]:
    seen = v10.identifiers(text)
    for token in REFERENCE.findall(text or ""):
        if token not in seen:
            seen.append(token)
    return seen


class IdIndex(v10.IdIndex):
    """idx-1.0's index plus numbered references."""

    def __init__(self, texts: Dict[str, str]):
        super().__init__(texts)
        earliest: Dict[str, tuple] = {}
        by_suffix: Dict[str, str] = {}
        for node_id in sorted(texts):
            suffix = node_id.split("_", 1)[-1]
            by_suffix[suffix] = node_id
            for match in REFERENCE.finditer(texts[node_id] or ""):
                if match.start() > DEFINING_WINDOW:
                    break
                token = match.group(1)
                if token not in earliest or match.start() < earliest[token][0]:
                    earliest[token] = (match.start(), node_id)
        for token, (_, node_id) in earliest.items():
            self.defining.setdefault(token, by_suffix.get(token.replace("/", "_"), node_id))
        for suffix, node_id in by_suffix.items():
            token = suffix.replace("_", "/")
            if REFERENCE.fullmatch(token):
                self.defining.setdefault(token, node_id)

    def lookup(self, query: str) -> List[str]:
        nodes: List[str] = []
        for token in identifiers(query):
            node = self.defining.get(token)
            if node and node not in nodes:
                nodes.append(node)
        return nodes
