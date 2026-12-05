# Document ingestion (Stage 8)

Users upload documents into a **knowledge base** (KB). Each upload becomes a persistent,
searchable set of chunks in a per-KB vector collection plus entities and typed relations in
the graph, each tied to the chunk it came from.

```
POST /documents ──► validate ──► store original ──► job (pending)
                                                        │  in-process worker (ADR-0004)
                                                        ▼
        parse ─► chunk ─► store chunks ─► embed (Chroma kb_<id>) ─► extract ─► verify ─► store graph
                                                        │
                                   document: completed | failed (error kept, retry allowed)
```

## API

| Method and path | Purpose |
|---|---|
| `POST /knowledge-bases` `{name, description}` | create a KB (409 if the name exists) |
| `GET /knowledge-bases`, `GET /knowledge-bases/{kb_id}` | list / one, with document, chunk, vector, entity and relation counts |
| `POST /documents` (multipart `file`, optional form `kb_id`) | upload; **202** with `document` and `job`. Same content in the same KB: **200**, `duplicate: true`, the existing document. No `kb_id`: the `default` KB |
| `GET /documents?kb_id=` | list, with `stale` (which versions changed since ingestion) |
| `GET /documents/{id}` | document, its jobs and `stale` |
| `GET /documents/{id}/chunks?with_relations=true` | chunks with page, section, offsets and their typed relations |
| `GET /documents/{id}/history` | every job event (queued, started, each step with its time, completed / failed) |
| `POST /documents/{id}/retry` | re-run a **failed** document (409 otherwise) |
| `POST /documents/{id}/reingest?force=` | re-run when the parser, chunker settings, embedding model or extractor changed; `force=true` to re-run anyway |
| `DELETE /documents/{id}` | remove the file, vectors, chunks, mentions and the relations the document was evidence for (409 while processing) |
| `GET /jobs/{id}` | job status, attempts, error and metrics (timings per step, chunk throughput) |
| `GET /knowledge-bases/{kb_id}/graph?verified_only=` | entities and relations |
| `GET /knowledge-bases/{kb_id}/lookup?identifier=TX-440` | exact-identifier index: the chunks that state a code or number |

Errors use the common schema `{"error": {code, message, request_id}}`. Upload errors: 400
(empty, no name), 413 (over `MAX_UPLOAD_MB`), 415 (type not allowed, or content does not
match the extension).

## Steps

1. **Validation** (`app/ingestion/validation.py`). Bare file name (no paths or control
   characters). Allowed: `.pdf`, `.docx`, `.md`/`.markdown`, `.txt`. The type is decided from the
   bytes: `%PDF-`, a zip with `word/document.xml`, text without NUL bytes. Duplicates are found
   by the SHA-256 of the content, per KB (also a database constraint).
2. **Parsing** (`parsers.py`, `parse-1.0`). Blocks of kind heading, paragraph or table, each with
   the page it starts on and its section path ("Wards > Devices").
   - PDF (pypdf): pages; headings from the outline, numbered lines ("2.1 Scope") and short
     upper-case lines; tables from rows that line up in columns (approximate, reported as a
     warning); title from the PDF metadata. Pages without text are reported.
   - DOCX (standard library zip + XML): `Heading n` and `Title` styles, tables, page breaks,
     title from `docProps/core.xml`.
   - Markdown: ATX and setext headings, pipe tables, code fences. Text: paragraphs.
   - A document with no extractable text fails with "no extractable text (a scanned PDF needs
     OCR, which is not supported yet)". It is never stored empty.
3. **Chunking** (`chunking.py`, `chunk-1.0`). Sections are never crossed. Paragraphs are packed up
   to `CHUNK_SIZE` characters, splitting long ones at sentence ends and then at words;
   `CHUNK_OVERLAP` whole words carry into the next chunk of the same section. Tables are chunked
   by rows with the header repeated. Ids are stable:
   `<doc_id>-c<sha256(doc_id, offset, text)[:12]>`. Empty and duplicate chunks are dropped.
4. **Embedding** (`embedding.py`). The research model (`EMBEDDING_MODEL`, 384 dims), loaded once,
   batches of 32. One Chroma collection per KB (`kb_<id>` under `KB_STORE_DIR`) records the model
   and dimension; writing another model's vectors into it is refused, and every vector's
   dimension is checked. Measured: 40-page PDF, 400 chunks in 4.2 s end to end on CPU
   (about 112 chunks/s; embedding is 94% of the time).
5. **Graph** (`extraction.py`). `GRAPH_EXTRACTOR=rule` (default, no model call): identifiers
   (TX-440, AE-2026-016, 2026/01: idx-1.1's patterns), capitalised names typed by their head noun,
   and typed relations from the verb phrase between two entities in a sentence
   (`applies_to`, `located_in`, `caused_by`, `serves` ...; the verb carries over a list),
   confidence 0.6; other pairs in a sentence are `co_mentioned`, 0.3. `GRAPH_EXTRACTOR=llm` asks
   the configured model for JSON per chunk, confidence 0.8. Names are normalised (case, dashes,
   leading article) and entity and relation ids are deterministic hashes, so re-ingest gives
   the same ids. **Verification is separate from confidence:** each relation is checked with
   relver's endpoint-mention rule (both names in the evidence sentence, the sentence in the
   chunk) and stored as `supported` or `unsupported`. Every chunk carries its typed relations
   (R3) and every entity its mentions, which for identifiers is the exact-ID index (R4).
6. **Lifecycle** (`service.py`, `worker.py`). Job states `pending`, `processing`, `completed`,
   `failed`; documents the same. One in-process worker (ADR-0004) claims jobs atomically; jobs a
   crash left in `processing` are re-queued at start. Each run first removes what an earlier run
   stored, so retry and re-ingest never duplicate, and a failed run removes its partial output.
   Deleting a document keeps its history; an entity is deleted only when no other document
   mentions or relates it.

## Configuration

`DATABASE_URL` (`sqlite:///db/app.sqlite3`), `KB_STORE_DIR`, `UPLOAD_DIR`, `MAX_UPLOAD_MB`,
`CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBEDDING_MODEL`, `EMBEDDING_DIM`, `INGESTION_WORKER_ENABLED`,
`GRAPH_EXTRACTOR`. The test profile uses temporary stores and no worker. `/ready` reports the
metadata schema version, waiting jobs and whether the worker is alive.

## Limits (deliberate, for later stages)

- No OCR (scanned PDFs fail with a clear error).
- PDF tables come from text layout; cell boundaries are approximate.
- The rule extractor finds identifiers and multi-word capitalised names; single-word names and
  relations not expressed as "A <verb> B" in one sentence become `co_mentioned` or are missed.
  The LLM extractor covers more at the cost of one model call per chunk.
- Retrieval over the KB stores (vector + graph + exact-ID): [RETRIEVAL.md](RETRIEVAL.md) (Stage 9).
  Answering with the RLM loop and the checks over them is Stage 10.
- One worker and SQLite: one instance. Postgres and an external queue come with multi-user
  (ADR-0002, ADR-0004).
