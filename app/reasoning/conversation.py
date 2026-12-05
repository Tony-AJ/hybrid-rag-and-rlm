"""Conversation context for follow-up questions (Stage 11).

A follow-up such as "and what is its rating?" names nothing the knowledge base
knows, so retrieval would have nothing to seed from. When a question names no
KB entity, the latest earlier question of the conversation that does name one
is attached to it:

    and what is its rating? (Earlier question in this conversation: Which procedure applies to the TX-440?)

Only the user's own earlier questions are used, never earlier answers. An
answer is model output: reusing it as context would let an unchecked claim
reach the next prompt as if the user had stated it, and the evidence gate
treats names in the question as given. The effective question and the message
it drew from are recorded with the new message.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

PREFIX = " (Earlier question in this conversation: "
MAX_CONTEXT_CHARS = 500


def contextualise(
    question: str, earlier: List[Dict[str, Any]], registry: Any, max_chars: int
) -> Tuple[str, Optional[str]]:
    """(effective question, id of the message whose question was attached or None)."""
    if not earlier or registry.mentions(question):
        return question, None
    for message in earlier:  # newest first
        previous = message["question"].strip()
        if not registry.mentions(previous):
            continue
        room = min(MAX_CONTEXT_CHARS, max_chars - len(question) - len(PREFIX) - 1)
        if room < 20:
            return question, None
        if len(previous) > room:
            previous = previous[: room - 1].rstrip() + "\u2026"
        return f"{question}{PREFIX}{previous})", message["id"]
    return question, None
