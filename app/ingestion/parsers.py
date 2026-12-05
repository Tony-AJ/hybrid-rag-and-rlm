"""Document parsers (Stage 8 step 2): PDF, DOCX, Markdown and plain text.

Each parser returns a `ParsedDocument`: ordered blocks (heading, paragraph or table)
with the page they start on and the section (heading path) they belong to, plus the
title and any warnings. A document without extractable text raises `ParseError`;
it is never stored as empty. OCR for scanned PDFs is a later capability.

DOCX is read with the standard library (zip + XML), so no extra dependency.
PDF text comes from pypdf, which has no table model: rows of a PDF table are kept
as text, and rows that line up in columns are detected and marked as a table.
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple
from xml.etree import ElementTree

PARSER_VERSION = "parse-1.0"


class ParseError(ValueError):
    """The file cannot be turned into text (corrupt, encrypted, scanned, empty)."""


@dataclass
class Block:
    kind: str  # heading | paragraph | table
    text: str
    page: Optional[int] = None
    section: str = ""
    level: int = 0  # heading level, 1 = top


@dataclass
class ParsedDocument:
    title: Optional[str]
    blocks: List[Block]
    page_count: Optional[int] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def text_length(self) -> int:
        return sum(len(b.text) for b in self.blocks)

    def counts(self) -> Dict[str, int]:
        out = {"heading": 0, "paragraph": 0, "table": 0}
        for b in self.blocks:
            out[b.kind] += 1
        return out


WS = re.compile(r"[ \t  -​  　]+")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").replace("\r\n", "\n").replace("\r", "\n")
    return WS.sub(" ", text).strip()


class Sections:
    """Heading stack -> section path ("Introduction > Scope")."""

    def __init__(self) -> None:
        self.stack: List[Tuple[int, str]] = []

    def enter(self, level: int, title: str) -> None:
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, title))

    @property
    def path(self) -> str:
        return " > ".join(t for _, t in self.stack)


def finish(blocks: List[Block], title: Optional[str], **kwargs) -> ParsedDocument:
    blocks = [b for b in blocks if b.text]
    if not any(b.kind != "heading" for b in blocks):
        raise ParseError("no extractable text (a scanned PDF needs OCR, which is not supported yet)")
    if not title:
        title = next((b.text for b in blocks if b.kind == "heading"), None) or blocks[0].text[:80]
    return ParsedDocument(title=title, blocks=blocks, **kwargs)


# ================================ Markdown / text ============================

ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


def _table_row(line: str) -> str:
    cells = [clean(c) for c in line.strip().strip("|").split("|")]
    return " | ".join(cells)


def parse_markdown(data: bytes) -> ParsedDocument:
    text = decode_text(data)
    lines = text.split("\n")
    blocks: List[Block] = []
    sections = Sections()
    para: List[str] = []
    table: List[str] = []
    in_code = False

    def flush_para() -> None:
        if para:
            blocks.append(Block("paragraph", clean(" ".join(para)), section=sections.path))
            para.clear()

    def flush_table() -> None:
        if table:
            blocks.append(Block("table", "\n".join(table), section=sections.path))
            table.clear()

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            para.append(stripped)
            continue
        match = ATX.match(stripped)
        setext = (
            i + 1 < len(lines)
            and stripped
            and re.fullmatch(r"=+|-+", lines[i + 1].strip() or "x")
            and not stripped.startswith("|")
        )
        if match or setext:
            flush_para()
            flush_table()
            level = len(match.group(1)) if match else (1 if lines[i + 1].strip().startswith("=") else 2)
            heading = clean(match.group(2) if match else stripped)
            sections.enter(level, heading)
            blocks.append(Block("heading", heading, section=sections.path, level=level))
            continue
        if re.fullmatch(r"=+|-+", stripped) and blocks and blocks[-1].kind == "heading":
            continue  # setext underline
        if stripped.startswith("|"):
            flush_para()
            if not TABLE_SEPARATOR.match(stripped):
                table.append(_table_row(stripped))
            continue
        flush_table()
        if not stripped:
            flush_para()
            continue
        para.append(stripped)
    flush_para()
    flush_table()
    title = next((b.text for b in blocks if b.kind == "heading" and b.level == 1), None)
    return finish(blocks, title)


def decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16") if data[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig",):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    try:
        return data.decode("cp1252")
    except UnicodeDecodeError as exc:
        raise ParseError(f"text is not UTF-8 or Windows-1252: {exc}") from exc


def parse_text(data: bytes) -> ParsedDocument:
    text = decode_text(data).replace("\r\n", "\n")
    blocks = [Block("paragraph", clean(p.replace("\n", " "))) for p in re.split(r"\n\s*\n", text)]
    return finish(blocks, None)


# ================================== DOCX ====================================

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def parse_docx(data: bytes) -> ParsedDocument:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise ParseError(f"not a readable DOCX file: {exc}") from exc
    title = None
    if "docProps/core.xml" in archive.namelist():
        core = ElementTree.fromstring(archive.read("docProps/core.xml"))
        node = core.find("{http://purl.org/dc/elements/1.1/}title")
        title = clean(node.text) if node is not None and node.text else None

    body = root.find(f"{W}body")
    blocks: List[Block] = []
    sections = Sections()
    page = 1
    for element in list(body) if body is not None else []:
        if element.tag == f"{W}p":
            style = element.find(f"{W}pPr/{W}pStyle")
            style_name = style.get(f"{W}val", "") if style is not None else ""
            text = clean("".join(t.text or "" for t in element.iter(f"{W}t")))
            breaks = sum(1 for br in element.iter(f"{W}br") if br.get(f"{W}type") == "page")
            breaks += sum(1 for _ in element.iter(f"{W}lastRenderedPageBreak"))
            level_match = re.match(r"(?i)heading\s*(\d)", style_name)
            if text and (level_match or style_name.lower() == "title"):
                level = int(level_match.group(1)) if level_match else 1
                sections.enter(level, text)
                blocks.append(Block("heading", text, page, sections.path, level))
            elif text:
                blocks.append(Block("paragraph", text, page, sections.path))
            page += breaks
        elif element.tag == f"{W}tbl":
            rows = []
            for tr in element.iter(f"{W}tr"):
                cells = [clean("".join(t.text or "" for t in tc.iter(f"{W}t"))) for tc in tr.findall(f"{W}tc")]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append(Block("table", "\n".join(rows), page, sections.path))
    return finish(blocks, title, page_count=page)


# =================================== PDF ====================================

NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+[A-Z][^.!?]{1,80}$")
COLUMNS = re.compile(r"\S(?: {2,}|\t)\S")


def _is_heading(line: str, outline: set) -> int:
    if line.lower() in outline:
        return 1
    match = NUMBERED_HEADING.match(line)
    if match:
        return match.group(1).count(".") + 1
    words = line.split()
    if 1 <= len(words) <= 8 and line.isupper() and any(c.isalpha() for c in line) and not line.endswith("."):
        return 1
    return 0


def _flush_pdf(blocks: List[Block], para: List[str], table: List[str], page: int, sections: Sections) -> None:
    """Close the open paragraph and table of a PDF page."""
    if para:
        blocks.append(Block("paragraph", clean(" ".join(para)), page, sections.path))
        para.clear()
    if len(table) >= 2:
        rows = "\n".join(" | ".join(re.split(r" {2,}|\t", r.strip())) for r in table)
        blocks.append(Block("table", rows, page, sections.path))
    elif table:
        blocks.append(Block("paragraph", clean(table[0]), page, sections.path))
    table.clear()


def parse_pdf(data: bytes) -> ParsedDocument:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ParseError("the PDF is encrypted")
        pages = [page.extract_text() or "" for page in reader.pages]
    except ParseError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise ParseError(f"not a readable PDF: {exc}") from exc

    outline: set = set()
    try:

        def walk(items) -> None:
            for item in items:
                if isinstance(item, list):
                    walk(item)
                elif getattr(item, "title", None):
                    outline.add(clean(item.title).lower())

        walk(reader.outline)
    except Exception:  # an unreadable outline is not fatal
        pass

    meta_title = None
    if reader.metadata and reader.metadata.title:
        meta_title = clean(str(reader.metadata.title)) or None

    blocks: List[Block] = []
    sections = Sections()
    warnings: List[str] = []
    for number, page_text in enumerate(pages, start=1):
        if not page_text.strip():
            warnings.append(f"page {number} has no extractable text")
            continue
        lines = [line.rstrip() for line in page_text.replace("\r", "").split("\n")]
        para: List[str] = []
        table: List[str] = []
        flush = partial(_flush_pdf, blocks, para, table, number, sections)

        for raw in lines:
            line = clean(raw)
            if not line:
                flush()
                continue
            if COLUMNS.search(raw.strip()):
                if para:
                    flush()
                table.append(raw)
                continue
            if table:
                flush()
            level = _is_heading(line, outline)
            if level:
                flush()
                sections.enter(level, line)
                blocks.append(Block("heading", line, number, sections.path, level))
                continue
            # A line ending a sentence closes the paragraph only at a blank line; wrapped lines join.
            para.append(line)
        flush()
    doc = finish(blocks, meta_title, page_count=len(pages), warnings=warnings)
    if any(b.kind == "table" for b in doc.blocks):
        doc.warnings.append("PDF tables are detected from column spacing; cell boundaries are approximate")
    return doc


# ================================ Dispatch ==================================

PARSERS: Dict[str, Callable[[bytes], ParsedDocument]] = {
    "application/pdf": parse_pdf,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": parse_docx,
    "text/markdown": parse_markdown,
    "text/plain": parse_text,
}


def parse(data: bytes, media_type: str) -> ParsedDocument:
    if media_type not in PARSERS:
        raise ParseError(f"unsupported media type {media_type}")
    return PARSERS[media_type](data)
