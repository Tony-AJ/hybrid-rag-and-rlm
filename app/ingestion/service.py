"""Ingestion service (Stage 8): upload -> parse -> chunk -> embed -> graph, with a lifecycle.

Document states: pending -> processing -> completed | failed. Each run is a job
(`ingest`, `retry`, `reingest`) with its own record, metrics and event history.

Processing is idempotent: a run first removes whatever an earlier run of the same
document stored (vectors, chunks, graph edges), so a crash, retry or re-ingest
never leaves duplicates. A failed run cleans up its partial output and records the
error; the original file is kept so the job can be retried.

Deleting a document removes its vectors, chunks, mentions and the relations its
chunks were the evidence for; an entity is removed only when nothing else
mentions or relates it. The processing history is kept.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import threading
import time
from functools import wraps
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.ingestion import chunking, extraction, parsers
from app.ingestion.embedding import Embedder, KBVectorStore
from app.ingestion.validation import UploadRejected, detect_media_type, safe_name
from app.storage.db import SHARED_WORKSPACE
from app.storage.repos import Repos

log = logging.getLogger("app.ingestion")
DEFAULT_KB = "default"


class Conflict(RuntimeError):
    """The request is valid but the document's state does not allow it (HTTP 409)."""


class NotFound(LookupError):
    pass


def _writes(method):
    """Hold the service's write lock: backups wait for it, so they never copy a half-written store."""

    @wraps(method)
    def locked(self, *args, **kwargs):
        with self.write_lock:
            return method(self, *args, **kwargs)

    return locked


class IngestionService:
    def __init__(
        self,
        repos: Repos,
        vectors: KBVectorStore,
        embedder: Embedder,
        extractor_factory: Callable[[], Any],
        upload_dir: str,
        max_upload_bytes: int,
        chunk_size: int,
        chunk_overlap: int,
    ):
        self.repos = repos
        self.vectors = vectors
        self.embedder = embedder
        self.extractor_factory = extractor_factory
        self.upload_dir = Path(upload_dir)
        self.max_upload_bytes = max_upload_bytes
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.on_job: Optional[Callable[[], None]] = None  # worker wake-up
        # Held while vectors, the graph or stored files change (processing, delete); a backup takes it (Stage 16).
        # Uploads do not take it: they write a .part file and rename it, and backups skip .part files.
        self.write_lock = threading.RLock()

    # ------------------------------------------------------------ versions
    def versions(self) -> Dict[str, str]:
        return {
            "parser_version": parsers.PARSER_VERSION,
            "chunker_version": f"{chunking.CHUNKER_VERSION}/{self.chunk_size}/{self.chunk_overlap}",
            "embedding_model": self.embedder.model,
            "extractor_version": self.extractor_factory().version,
        }

    # ------------------------------------------------------------ knowledge bases
    def create_kb(
        self,
        name: str,
        description: str = "",
        settings: Optional[Dict[str, Any]] = None,
        workspace_id: str = SHARED_WORKSPACE,
    ) -> Dict[str, Any]:
        """A new knowledge base in a workspace; names are unique within the workspace."""
        name = name.strip()
        if not name:
            raise UploadRejected("a knowledge base needs a name")
        if self.repos.workspaces.get(workspace_id) is None:
            raise NotFound(f"no workspace {workspace_id}")
        if self.repos.kbs.by_name(name, workspace_id):
            raise Conflict(f"a knowledge base named {name!r} already exists in this workspace")
        return self.repos.kbs.create(name, self.embedder.model, self.embedder.dim, description, settings, workspace_id)

    def kb(self, kb_id: Optional[str], workspace_id: str = SHARED_WORKSPACE) -> Dict[str, Any]:
        """A knowledge base by id; None means the workspace's "default" one, created on first use."""
        if kb_id is None:
            return self.repos.kbs.by_name(DEFAULT_KB, workspace_id) or self.repos.kbs.create(
                DEFAULT_KB, self.embedder.model, self.embedder.dim, "created on first upload", None, workspace_id
            )
        kb = self.repos.kbs.get(kb_id)
        if kb is None:
            raise NotFound(f"no knowledge base {kb_id}")
        return kb

    def update_kb(
        self,
        kb_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        settings: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Rename, describe, or replace the answer defaults (`settings`) of a knowledge base."""
        kb = self.kb(kb_id)
        fields: Dict[str, Any] = {}
        if name is not None:
            name = name.strip()
            if not name:
                raise UploadRejected("a knowledge base needs a name")
            other = self.repos.kbs.by_name(name, kb["workspace_id"])
            if other and other["id"] != kb_id:
                raise Conflict(f"a knowledge base named {name!r} already exists in this workspace")
            fields["name"] = name
        if description is not None:
            fields["description"] = description
        if settings is not None:
            fields["settings"] = settings
        return self.repos.kbs.update(kb["id"], **fields) if fields else kb

    @_writes
    def delete_kb(self, kb_id: str) -> Dict[str, Any]:
        """Delete a knowledge base with its documents, files, vectors, graph and traces."""
        kb = self.kb(kb_id)
        docs = self.repos.documents.list(kb["id"])
        busy = [d["id"] for d in docs if d["status"] == "processing"]
        if busy:
            raise Conflict(f"documents are being processed: {busy}; delete when their jobs have finished")
        totals = dict.fromkeys(
            ("documents_removed", "chunks_removed", "vectors_removed", "relations_removed", "entities_removed"), 0
        )
        for doc in docs:
            removed = self.delete(doc["id"])
            totals["documents_removed"] += 1
            for key in totals:
                totals[key] += removed.get(key, 0)
        totals["vectors_removed"] += self.vectors.drop(kb["id"])
        folder = self.upload_dir / kb["id"]
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
        rest = self.repos.kbs.delete(kb["id"])
        totals["entities_removed"] += rest.pop("entities_removed")
        return {"kb_id": kb["id"], "name": kb["name"], **totals, **rest}

    # ------------------------------------------------------------ upload
    def upload(
        self,
        filename: str,
        data: bytes,
        kb_id: Optional[str] = None,
        workspace_id: str = SHARED_WORKSPACE,
        replaces: Optional[str] = None,
    ) -> Tuple[Dict, Dict, bool]:
        """Store a file and queue its ingestion. With `replaces`, the file is a new version of that
        document: the old version keeps answering until the new one completes, then it is removed."""
        name = safe_name(filename)
        media_type = detect_media_type(name, data, self.max_upload_bytes)
        kb = self.kb(kb_id, workspace_id)
        version, previous = 1, None
        if replaces:
            previous = self.document(replaces)
            if previous["kb_id"] != kb["id"]:
                raise Conflict("a new version must be uploaded to the knowledge base of the document it replaces")
            pending = self.repos.db.one(
                "SELECT id FROM documents WHERE replaces = ? AND status IN ('pending', 'processing')", (replaces,)
            )
            if pending:
                raise Conflict(f"a new version of this document is already being ingested: {pending['id']}")
            version = int(previous.get("version") or 1) + 1
        if kb["embedding_model"] != self.embedder.model:
            raise Conflict(
                f"knowledge base {kb['name']} uses {kb['embedding_model']}; this server embeds with "
                f"{self.embedder.model}"
            )
        digest = hashlib.sha256(data).hexdigest()
        existing = self.repos.documents.by_hash(kb["id"], digest)
        if existing:
            jobs = self.repos.jobs.for_document(existing["id"])
            return existing, jobs[-1] if jobs else None, True

        doc = self.repos.documents.create(
            kb_id=kb["id"],
            filename=name,
            media_type=media_type,
            size_bytes=len(data),
            sha256=digest,
            stored_path="",
            version=version,
            replaces=previous["id"] if previous else None,
        )
        folder = self.upload_dir / kb["id"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{doc['id']}{PurePosixPath(name).suffix.lower()}"
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        self.repos.documents.update(doc["id"], stored_path=str(path))
        job = self.repos.jobs.create(doc["id"], "ingest")
        self._wake()
        return self.repos.documents.get(doc["id"]), job, False

    # ------------------------------------------------------------ lifecycle
    def document(self, doc_id: str) -> Dict[str, Any]:
        doc = self.repos.documents.get(doc_id)
        if doc is None:
            raise NotFound(f"no document {doc_id}")
        return doc

    def retry(self, doc_id: str) -> Dict[str, Any]:
        doc = self.document(doc_id)
        if doc["status"] != "failed":
            raise Conflict(f"only a failed document can be retried; this one is {doc['status']}")
        job = self.repos.jobs.create(doc_id, "retry")
        self.repos.documents.update(doc_id, status="pending", error=None)
        self._wake()
        return job

    def stale(self, doc: Dict[str, Any]) -> List[str]:
        return [k for k, v in self.versions().items() if doc.get(k) != v]

    def reingest(self, doc_id: str, force: bool = False) -> Dict[str, Any]:
        doc = self.document(doc_id)
        if doc["status"] in ("pending", "processing"):
            raise Conflict(f"the document is {doc['status']}")
        if not force and doc["status"] == "completed" and not self.stale(doc):
            raise Conflict(
                "the document is up to date with the current parser, chunker, embedding model and "
                "extractor; pass force=true to re-ingest anyway"
            )
        job = self.repos.jobs.create(doc_id, "reingest")
        self.repos.documents.update(doc_id, status="pending", error=None)
        self._wake()
        return job

    @_writes
    def delete(self, doc_id: str) -> Dict[str, Any]:
        doc = self.document(doc_id)
        if doc["status"] == "processing":
            raise Conflict("the document is being processed; delete it when the job has finished")
        removed = self._remove_outputs(doc)
        for job in self.repos.jobs.for_document(doc_id):
            self.repos.jobs.event(job, "document_deleted", doc["filename"])
        self.repos.db.execute("DELETE FROM jobs WHERE document_id = ?", (doc_id,))
        self.repos.documents.delete(doc_id)
        if doc["stored_path"]:
            Path(doc["stored_path"]).unlink(missing_ok=True)
        return {"document_id": doc_id, **removed}

    def _remove_outputs(self, doc: Dict[str, Any]) -> Dict[str, int]:
        chunk_ids = self.repos.chunks.ids_for_document(doc["id"])
        vectors = self.vectors.delete(doc["kb_id"], chunk_ids)
        graph = self.repos.graph.remove_document(doc["id"])
        chunks = self.repos.delete_chunks(doc["id"])
        return {"chunks_removed": chunks, "vectors_removed": vectors, **graph}

    def _reusable_vectors(self, doc: Dict[str, Any]) -> Dict[str, List[float]]:
        """Vectors of chunks this run may produce again: the document's own (a re-ingest) and the version it
        replaces. Keyed by chunk text, so only identical text reuses a vector."""
        try:
            reuse = self.vectors.vectors_by_text(doc["kb_id"], ids=self.repos.chunks.ids_for_document(doc["id"]))
            if doc.get("replaces") and self.repos.documents.get(doc["replaces"]) is not None:
                reuse.update(self.vectors.vectors_by_text(doc["kb_id"], where={"document_id": doc["replaces"]}))
            return reuse
        except Exception as exc:  # reuse is an optimisation: never let it fail an ingestion
            log.warning("vector reuse skipped for %s: %s", doc["id"], exc)
            return {}

    def _supersede(self, doc: Dict[str, Any], job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Remove the version this document replaces, once this one is searchable."""
        old_id = doc.get("replaces")
        if not old_id or self.repos.documents.get(old_id) is None:
            return None
        try:
            removed = self.delete(old_id)
        except Conflict as exc:  # the old version is mid-reingest; it stays and the event says why
            self.repos.jobs.event(job, "supersede_skipped", str(exc))
            return None
        self.repos.jobs.event(job, "superseded", old_id)
        return removed

    def _wake(self) -> None:
        if self.on_job:
            self.on_job()

    # ------------------------------------------------------------ processing
    def run_next(self) -> Optional[Dict[str, Any]]:
        """Claim and process one pending job (the worker's step; tests call it directly)."""
        with self.write_lock:
            job = self.repos.jobs.claim_next()
            if job is None:
                return None
            self.process(job)
        return self.repos.jobs.get(job["id"])

    def run_pending(self) -> int:
        n = 0
        while self.run_next():
            n += 1
        return n

    def process(self, job: Dict[str, Any]) -> None:
        doc = self.repos.documents.get(job["document_id"])
        if doc is None:
            self.repos.jobs.finish(job, "failed", "the document no longer exists")
            return
        self.repos.documents.update(doc["id"], status="processing", error=None)
        timings: Dict[str, float] = {}
        started = time.perf_counter()

        def step(name: str, fn: Callable[[], Any]) -> Any:
            t = time.perf_counter()
            out = fn()
            timings[name] = round((time.perf_counter() - t) * 1000, 1)
            self.repos.jobs.event(job, f"step:{name}", f"{timings[name]} ms")
            return out

        try:
            reuse = step("collect_vectors", lambda: self._reusable_vectors(doc))
            previous = step("cleanup", lambda: self._remove_outputs(doc))
            data = Path(doc["stored_path"]).read_bytes()
            parsed = step("parse", lambda: parsers.parse(data, doc["media_type"]))
            chunks = step(
                "chunk", lambda: chunking.chunk_document(parsed, doc["id"], self.chunk_size, self.chunk_overlap)
            )
            if not chunks:
                raise parsers.ParseError("the document produced no chunks")
            records = [c.record(doc["id"], doc["kb_id"]) for c in chunks]
            step("store_chunks", lambda: self.repos.chunks.insert_many(records))
            meta = [
                {
                    "document_id": doc["id"],
                    "kb_id": doc["kb_id"],
                    "ordinal": c.ordinal,
                    "kind": c.kind,
                    "page": c.page if c.page is not None else -1,
                    "section": c.section,
                    "filename": doc["filename"],
                    "title": parsed.title or "",
                }
                for c in chunks
            ]
            embedded = step(
                "embed",
                lambda: self.vectors.add(
                    doc["kb_id"], self.embedder, [c.id for c in chunks], [c.text for c in chunks], meta, reuse
                ),
            )
            extractor = self.extractor_factory()
            graph = step("extract", lambda: extractor.extract(records))
            verified = step("verify", lambda: extraction.verify(graph, records))
            stored = step("store_graph", lambda: self.repos.graph.store(doc["kb_id"], doc["id"], graph))
            self.repos.documents.update(
                doc["id"],
                status="completed",
                title=parsed.title,
                page_count=parsed.page_count,
                chunk_count=len(chunks),
                entity_count=stored["entities"],
                relation_count=stored["relations"],
                **self.versions(),
            )
            metrics = {
                "timings_ms": timings,
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
                "blocks": parsed.counts(),
                "warnings": parsed.warnings,
                "chunks": len(chunks),
                "embedding": embedded,
                "relations": verified,
                "entities": stored["entities"],
                "replaced": previous,
            }
            superseded = self._supersede(doc, job)
            if superseded:
                metrics["superseded"] = superseded
            self.repos.jobs.finish(job, "completed", metrics=metrics)
            log.info(
                "ingested %s: %d chunks, %d entities, %d relations",
                doc["id"],
                len(chunks),
                stored["entities"],
                stored["relations"],
            )
        except Exception as exc:  # the job records every failure; nothing half-stored remains
            message = f"{type(exc).__name__}: {exc}"[:1000]
            log.warning("ingestion of %s failed: %s", doc["id"], message)
            try:
                self._remove_outputs(doc)
            finally:
                self.repos.documents.update(doc["id"], status="failed", error=message)
                self.repos.jobs.finish(job, "failed", error=message, metrics={"timings_ms": timings})

    # ------------------------------------------------------------ reads
    def chunks(self, doc_id: str, with_relations: bool = True) -> List[Dict[str, Any]]:
        self.document(doc_id)
        out = self.repos.chunks.for_document(doc_id)
        if with_relations:
            for chunk in out:
                chunk["relations"] = self.repos.graph.relations_for_chunk(chunk["id"])
        return out

    def lookup(self, kb_id: str, identifier: str) -> List[Dict[str, Any]]:
        """Exact-identifier index: the chunks that state an identifier (R4)."""
        rows = self.repos.db.query(
            "SELECT c.id, c.document_id, c.ordinal, c.page, c.section, c.text FROM entities e"
            " JOIN mentions m ON m.entity_id = e.id JOIN chunks c ON c.id = m.chunk_id"
            " WHERE e.kb_id = ? AND e.normalized = ? ORDER BY c.document_id, c.ordinal",
            (kb_id, extraction.normalise(identifier)),
        )
        return [dict(r) for r in rows]
