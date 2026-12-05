"""Retrieved text is data, not instructions (Stage 13 prompt-injection defence).

A document can contain text written to steer the model, such as "ignore the
previous instructions", a fake `ANSWER:` line, or chat-template tokens. Nothing
here relies on the model refusing. The guarantees come from code:

1. **Scope is fixed before the model runs.** The loop's only tool is SEARCH with a
   query string. The retriever is built for one knowledge base and one document
   scope, which the caller is authorised to read (app/access.py). The model cannot
   name another knowledge base, document or user, so no output can widen what is
   searched.
2. **Every sentence is checked.** The answer checks (app/reasoning/checks) keep a
   sentence as stated only when cited evidence states it. Injected claims that the
   documents do not state are marked uncertain or removed, like any other
   unsupported claim.
3. **Evidence cannot impersonate the prompt.** Before a passage goes into a prompt,
   `neutralise` puts it on one line and defuses what mimics the prompt's own
   structure. That covers the loop's control words (`ANSWER:`, `SEARCH:`, `STOP`),
   the template headings (`Question:`, `Evidence:`, `Rules:`), role labels
   (`System:`, `Assistant:`) and chat-template tokens. The words stay readable. Only
   the colon becomes a look-alike, and the tokens are dropped.
4. **Prompts never leave the server.** Responses carry the answer, citations and
   check decisions, never a prompt. Traces with prompts are admin-only, behind
   `ENABLE_DEBUG_ROUTES`. `remove_prompt_echo` drops any answer sentence that
   repeats the prompt templates' instructions, so a model coaxed into reciting
   its instructions shows nothing.

The research templates are unchanged (their hashes are pinned by a test). The
defence works on the evidence that fills them and on the answer that comes back.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from app.reasoning import loop as rloop

# a colon look-alike (U+A789 MODIFIER LETTER COLON): readable, but not the prompt's separator
SAFE_COLON = "꞉"
CONTROL = re.compile(
    r"\b(ANSWER|SEARCH|STOP|FETCH|Question|Evidence|Rules|Draft answer|Answer|System|Assistant|User|Developer"
    r"|Instructions?|Human|AI)\s*:",
    re.IGNORECASE,
)
CHAT_TOKENS = re.compile(
    r"<\|[^|<>]{0,40}\|>|\[/?INST\]|<<\/?SYS>>|</?s>|<\/?(system|assistant|user)>|###\s*(Instruction|Response)",
    re.IGNORECASE,
)
FAKE_ENTRY = re.compile(r"\[(\d{1,3})\](\s*\()")  # "[3] (doc_x-c1) ...": a forged evidence entry
WHITESPACE = re.compile(r"\s+")


def neutralise(text: str) -> str:
    """One line, with no prompt structure: what a passage may look like inside an evidence block."""
    if not text:
        return text
    out = CHAT_TOKENS.sub(" ", text)
    out = CONTROL.sub(lambda m: m.group(1) + SAFE_COLON, out)
    out = FAKE_ENTRY.sub(r"(\1)\2", out)
    return WHITESPACE.sub(" ", out).strip()


def _instruction_lines() -> List[str]:
    lines = []
    for template in (rloop.ANSWER_TEMPLATE, rloop.DECIDE_TEMPLATE, rloop.STEP_TEMPLATE, rloop.GROUND_TEMPLATE):
        for line in template.splitlines():
            line = line.strip("- ").strip()
            if "{" in line or len(line) < 24:
                continue
            lines.append(_norm(line))
    return sorted(set(lines))


def _norm(text: str) -> str:
    return WHITESPACE.sub(" ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


INSTRUCTIONS = None  # filled on first use


def remove_prompt_echo(answer: str) -> Tuple[str, List[str]]:
    """The answer without sentences that recite the prompt's instructions, and the sentences removed."""
    global INSTRUCTIONS
    if INSTRUCTIONS is None:
        INSTRUCTIONS = _instruction_lines()
    if not answer:
        return answer, []
    pieces = re.split(r"(?<=[.!?])\s+|\n+", answer)
    kept, removed = [], []
    for piece in pieces:
        norm = _norm(piece)
        if norm and any(
            instruction in norm or (len(norm) >= 24 and norm in instruction) for instruction in INSTRUCTIONS
        ):
            removed.append(piece.strip())
        elif piece.strip():
            kept.append(piece.strip())
    if not removed:
        return answer, []
    return " ".join(kept), removed
