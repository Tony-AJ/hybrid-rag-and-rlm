"""Chunking (Stage 8 step 3): section-aware, size-bounded, stable ids.

- Text is the parser's cleaned block text (whitespace already normalised).
- A chunk never crosses a section boundary. Paragraphs are packed up to
  `chunk_size` characters; a longer paragraph is split at sentence ends, and a
  longer sentence at word boundaries.
- `chunk_overlap` characters (whole words) from the end of one chunk start the
  next one in the same section.
- Tables are chunked on their own, by rows, repeating the header row.
- Ids are stable: `<doc_id>-c<sha256(doc_id, char offset, text)[:12]>`, so
  re-ingesting the same file with the same settings gives the same ids.
- Empty chunks are skipped and exact duplicates within a document are dropped.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from app.ingestion.parsers import Block, ParsedDocument

CHUNKER_VERSION = "chunk-1.0"
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
MIN_CHARS = 3


@dataclass
class Chunk:
    id: str
    ordinal: int
    text: str
    kind: str  # text | table
    page: Optional[int]
    section: str
    char_start: int
    char_end: int
    sha256: str

    def record(self, document_id: str, kb_id: str) -> Dict:
        return {
            "id": self.id,
            "document_id": document_id,
            "kb_id": kb_id,
            "ordinal": self.ordinal,
            "text": self.text,
            "kind": self.kind,
            "page": self.page,
            "section": self.section,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "sha256": self.sha256,
        }


def _pieces(text: str, size: int) -> List[str]:
    """Split one paragraph into pieces no longer than size: sentences first, then words."""
    if len(text) <= size:
        return [text]
    out: List[str] = []
    for sentence in SENTENCE_END.split(text):
        if len(sentence) <= size:
            out.append(sentence)
            continue
        words, current = sentence.split(" "), ""
        for word in words:
            while len(word) > size:  # a single unbroken token longer than the chunk
                if current:
                    out.append(current)
                    current = ""
                out.append(word[:size])
                word = word[size:]
            if current and len(current) + 1 + len(word) > size:
                out.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
        if current:
            out.append(current)
    return out


def _tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return "" if overlap <= 0 else text
    cut = text[-overlap:]
    space = cut.find(" ")
    return cut[space + 1 :] if 0 <= space < len(cut) - 1 else cut


def chunk_document(doc: ParsedDocument, document_id: str, chunk_size: int, chunk_overlap: int) -> List[Chunk]:
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_size must be positive and chunk_overlap in [0, chunk_size)")

    # Offsets are into the document text: block texts joined by blank lines.
    offsets: List[int] = []
    position = 0
    for block in doc.blocks:
        offsets.append(position)
        position += len(block.text) + 2

    raw: List[tuple] = []  # (text, kind, page, section, start, end)

    def emit(text: str, kind: str, page, section, start: int, end: Optional[int] = None) -> None:
        text = text.strip()
        if len(text) >= MIN_CHARS:
            raw.append((text, kind, page, section, start, end if end is not None else start + len(text)))

    current, cur_start, cur_end, cur_page, cur_section = "", 0, 0, None, None

    def flush() -> None:
        nonlocal current
        if current:
            emit(current, "text", cur_page, cur_section, cur_start, cur_end)
        current = ""

    for block, start in zip(doc.blocks, offsets, strict=True):
        if block.kind == "heading":
            flush()
            cur_section = block.section
            continue
        if block.kind == "table":
            flush()
            rows = block.text.split("\n")
            header, body = rows[0], rows[1:] or []
            if len(block.text) <= chunk_size or not body:
                emit(block.text, "table", block.page, block.section, start)
                continue
            piece, piece_start = header, start
            for row in body:
                if len(piece) + 1 + len(row) > chunk_size and piece != header:
                    emit(piece, "table", block.page, block.section, piece_start)
                    piece = header
                piece = f"{piece}\n{row}"
            emit(piece, "table", block.page, block.section, piece_start, start + len(block.text))
            continue
        if block.section != cur_section:
            flush()
            cur_section = block.section
        local = 0
        for piece in _pieces(block.text, chunk_size):
            piece_start = start + max(block.text.find(piece, local), 0)
            local = piece_start - start + len(piece)
            piece_end = piece_start + len(piece)
            if not current:
                current, cur_start, cur_page = piece, piece_start, block.page
            elif len(current) + 1 + len(piece) <= chunk_size:
                current = f"{current} {piece}"
            else:
                tail = _tail(current, chunk_overlap)
                previous_end = cur_end
                flush()
                if tail and len(tail) + 1 + len(piece) <= chunk_size:
                    # The tail ends the previous chunk, so it starts len(tail) before that chunk's end.
                    current, cur_start = f"{tail} {piece}", previous_end - len(tail)
                else:
                    current, cur_start = piece, piece_start
                cur_page = block.page
            cur_end = piece_end
    flush()

    chunks: List[Chunk] = []
    seen = set()
    for text, kind, page, section, start, end in raw:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        stable = hashlib.sha256(f"{document_id}:{start}:{text}".encode("utf-8")).hexdigest()[:12]
        chunks.append(
            Chunk(
                f"{document_id}-c{stable}", len(chunks), text, kind, page, section or "", start, max(end, start), digest
            )
        )
    return chunks


def blocks_text(blocks: List[Block]) -> str:
    return "\n\n".join(b.text for b in blocks)
