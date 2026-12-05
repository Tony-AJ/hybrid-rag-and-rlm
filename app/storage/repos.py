"""Repositories over the metadata database (ADR-0002). Callers never write SQL."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from app.storage.db import Database

JOB_STATES = ("pending", "processing", "completed", "failed")
DOCUMENT_STATES = ("pending", "processing", "completed", "failed", "deleting")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def stable_id(prefix: str, *parts: str) -> str:
    return f"{prefix}_{hashlib.sha256('|'.join(parts).encode('utf-8')).hexdigest()[:16]}"


def as_dict(row: Any) -> Optional[Dict[str, Any]]:
    return dict(row) if row is not None else None


class KnowledgeBaseRepo:
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _row(row: Any) -> Optional[Dict[str, Any]]:
        kb = as_dict(row)
        if kb is not None:
            kb["settings"] = json.loads(kb.get("settings") or "{}")
        return kb

    def create(
        self,
        name: str,
        embedding_model: str,
        embedding_dim: int,
        description: str = "",
        settings: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        stamp = now()
        kb = {
            "id": new_id("kb"),
            "name": name,
            "description": description,
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
            "created_at": stamp,
            "settings": json.dumps(settings or {}, sort_keys=True),
            "updated_at": stamp,
        }
        self.db.execute(
            "INSERT INTO knowledge_bases (id, name, description, embedding_model, embedding_dim, created_at,"
            " settings, updated_at) VALUES (:id, :name, :description, :embedding_model, :embedding_dim,"
            " :created_at, :settings, :updated_at)",
            kb,
        )
        return self.get(kb["id"])

    def get(self, kb_id: str) -> Optional[Dict[str, Any]]:
        return self._row(self.db.one("SELECT * FROM knowledge_bases WHERE id = ?", (kb_id,)))

    def by_name(self, name: str) -> Optional[Dict[str, Any]]:
        return self._row(self.db.one("SELECT * FROM knowledge_bases WHERE name = ?", (name,)))

    def list(self, limit: Optional[int] = None, offset: int = 0) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM knowledge_bases ORDER BY created_at, id"
        params: tuple = ()
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params = (limit, offset)
        return [self._row(r) for r in self.db.query(sql, params)]

    def count(self) -> int:
        return self.db.one("SELECT COUNT(*) AS n FROM knowledge_bases")["n"]

    def update(self, kb_id: str, **fields: Any) -> Dict[str, Any]:
        if "settings" in fields:
            fields["settings"] = json.dumps(fields["settings"] or {}, sort_keys=True)
        fields["updated_at"] = now()
        sets = ", ".join(f"{k} = :{k}" for k in fields)
        self.db.execute(f"UPDATE knowledge_bases SET {sets} WHERE id = :id", {**fields, "id": kb_id})
        return self.get(kb_id)

    def delete(self, kb_id: str) -> Dict[str, int]:
        """Rows left after the documents were deleted: entities, traces, the KB itself."""
        with self.db.transaction() as cur:
            entities = cur.execute("DELETE FROM entities WHERE kb_id = ?", (kb_id,)).rowcount
            traces = cur.execute("DELETE FROM traces WHERE kb_id = ?", (kb_id,)).rowcount
            cur.execute("DELETE FROM knowledge_bases WHERE id = ?", (kb_id,))
        return {"entities_removed": entities, "traces_removed": traces}

    def stats(self, kb_id: str) -> Dict[str, int]:
        row = self.db.one(
            "SELECT (SELECT COUNT(*) FROM documents WHERE kb_id = ?) AS documents,"
            " (SELECT COUNT(*) FROM chunks WHERE kb_id = ?) AS chunks,"
            " (SELECT COUNT(*) FROM entities WHERE kb_id = ?) AS entities,"
            " (SELECT COUNT(*) FROM relations WHERE kb_id = ?) AS relations",
            (kb_id,) * 4,
        )
        return dict(row)


class DocumentRepo:
    def __init__(self, db: Database):
        self.db = db

    def create(self, **fields: Any) -> Dict[str, Any]:
        doc = {
            "id": new_id("doc"),
            "status": "pending",
            "title": None,
            "page_count": None,
            "chunk_count": 0,
            "entity_count": 0,
            "relation_count": 0,
            "parser_version": None,
            "chunker_version": None,
            "embedding_model": None,
            "extractor_version": None,
            "error": None,
            "created_at": now(),
            "updated_at": now(),
            **fields,
        }
        cols = ", ".join(doc)
        self.db.execute(f"INSERT INTO documents ({cols}) VALUES ({', '.join(':' + c for c in doc)})", doc)
        return doc

    def get(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one("SELECT * FROM documents WHERE id = ?", (doc_id,)))

    def by_hash(self, kb_id: str, sha256: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one("SELECT * FROM documents WHERE kb_id = ? AND sha256 = ?", (kb_id, sha256)))

    def list(self, kb_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if kb_id:
            rows = self.db.query("SELECT * FROM documents WHERE kb_id = ? ORDER BY created_at", (kb_id,))
        else:
            rows = self.db.query("SELECT * FROM documents ORDER BY created_at")
        return [dict(r) for r in rows]

    def page(
        self, kb_id: Optional[str] = None, status: Optional[str] = None, limit: int = 50, offset: int = 0
    ) -> Dict[str, Any]:
        where, params = [], []
        if kb_id:
            where.append("kb_id = ?")
            params.append(kb_id)
        if status:
            where.append("status = ?")
            params.append(status)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total = self.db.one(f"SELECT COUNT(*) AS n FROM documents{clause}", tuple(params))["n"]
        rows = self.db.query(
            f"SELECT * FROM documents{clause} ORDER BY created_at, id LIMIT ? OFFSET ?", (*params, limit, offset)
        )
        return {"total": total, "items": [dict(r) for r in rows]}

    def update(self, doc_id: str, **fields: Any) -> None:
        fields["updated_at"] = now()
        sets = ", ".join(f"{k} = :{k}" for k in fields)
        self.db.execute(f"UPDATE documents SET {sets} WHERE id = :id", {**fields, "id": doc_id})

    def delete(self, doc_id: str) -> None:
        self.db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


class JobRepo:
    def __init__(self, db: Database):
        self.db = db

    def create(self, document_id: str, kind: str) -> Dict[str, Any]:
        job = {
            "id": new_id("job"),
            "document_id": document_id,
            "kind": kind,
            "status": "pending",
            "attempts": 0,
            "error": None,
            "metrics": None,
            "created_at": now(),
            "started_at": None,
            "finished_at": None,
        }
        self.db.execute(
            "INSERT INTO jobs VALUES (:id, :document_id, :kind, :status, :attempts, :error, :metrics, "
            ":created_at, :started_at, :finished_at)",
            job,
        )
        self.event(job, "queued", kind)
        return job

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = as_dict(self.db.one("SELECT * FROM jobs WHERE id = ?", (job_id,)))
        if job and job["metrics"]:
            job["metrics"] = json.loads(job["metrics"])
        return job

    def for_document(self, document_id: str) -> List[Dict[str, Any]]:
        rows = self.db.query("SELECT * FROM jobs WHERE document_id = ? ORDER BY created_at", (document_id,))
        out = [dict(r) for r in rows]
        for job in out:
            job["metrics"] = json.loads(job["metrics"]) if job["metrics"] else None
        return out

    def claim_next(self) -> Optional[Dict[str, Any]]:
        """Atomically move the oldest pending job to processing."""
        with self.db.transaction() as cur:
            row = cur.execute("SELECT * FROM jobs WHERE status = 'pending' ORDER BY created_at LIMIT 1").fetchone()
            if row is None:
                return None
            cur.execute(
                "UPDATE jobs SET status = 'processing', attempts = attempts + 1, started_at = ?, error = NULL "
                "WHERE id = ? AND status = 'pending'",
                (now(), row["id"]),
            )
        job = self.get(row["id"])
        self.event(job, "started", f"attempt {job['attempts']}")
        return job

    def finish(
        self, job: Dict[str, Any], status: str, error: Optional[str] = None, metrics: Optional[Dict[str, Any]] = None
    ) -> None:
        assert status in ("completed", "failed")
        self.db.execute(
            "UPDATE jobs SET status = ?, error = ?, metrics = ?, finished_at = ? WHERE id = ?",
            (status, error, json.dumps(metrics) if metrics else None, now(), job["id"]),
        )
        self.event(job, status, error)

    def requeue(self, job_id: str, reason: str) -> None:
        self.db.execute("UPDATE jobs SET status = 'pending', finished_at = NULL WHERE id = ?", (job_id,))
        self.event(self.get(job_id), "requeued", reason)

    def recover(self) -> List[str]:
        """Jobs left in processing by a crash go back to pending (ADR-0004)."""
        stuck = [r["id"] for r in self.db.query("SELECT id FROM jobs WHERE status = 'processing'")]
        for job_id in stuck:
            self.requeue(job_id, "recovered after restart")
        return stuck

    def pending_count(self) -> int:
        return self.db.one("SELECT COUNT(*) AS n FROM jobs WHERE status IN ('pending', 'processing')")["n"]

    def event(self, job: Dict[str, Any], event: str, detail: Optional[str] = None) -> None:
        self.db.execute(
            "INSERT INTO job_events (job_id, document_id, at, event, detail) VALUES (?, ?, ?, ?, ?)",
            (job["id"], job["document_id"], now(), event, detail),
        )

    def history(self, document_id: str) -> List[Dict[str, Any]]:
        rows = self.db.query(
            "SELECT job_id, at, event, detail FROM job_events WHERE document_id = ? ORDER BY id", (document_id,)
        )
        return [dict(r) for r in rows]


class ChunkRepo:
    def __init__(self, db: Database):
        self.db = db

    def insert_many(self, chunks: Iterable[Dict[str, Any]]) -> None:
        with self.db.transaction() as cur:
            cur.executemany(
                "INSERT INTO chunks VALUES (:id, :document_id, :kb_id, :ordinal, :text, :kind, :page, "
                ":section, :char_start, :char_end, :sha256)",
                list(chunks),
            )

    def for_document(self, document_id: str) -> List[Dict[str, Any]]:
        rows = self.db.query("SELECT * FROM chunks WHERE document_id = ? ORDER BY ordinal", (document_id,))
        return [dict(r) for r in rows]

    def ids_for_document(self, document_id: str) -> List[str]:
        return [r["id"] for r in self.db.query("SELECT id FROM chunks WHERE document_id = ?", (document_id,))]

    def get(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one("SELECT * FROM chunks WHERE id = ?", (chunk_id,)))


class GraphRepo:
    """Entities, typed relations and mentions, each tied to its source chunk."""

    def __init__(self, db: Database):
        self.db = db

    def upsert_entity(self, cur: Any, kb_id: str, etype: str, name: str, normalized: str) -> str:
        row = cur.execute(
            "SELECT id FROM entities WHERE kb_id = ? AND type = ? AND normalized = ?", (kb_id, etype, normalized)
        ).fetchone()
        if row:
            return row["id"]
        entity_id = stable_id("ent", kb_id, etype, normalized)
        cur.execute("INSERT INTO entities VALUES (?, ?, ?, ?, ?)", (entity_id, kb_id, etype, name, normalized))
        return entity_id

    def store(self, kb_id: str, document_id: str, extraction: Dict[str, Any]) -> Dict[str, int]:
        """Write one document's mentions and relations in a single transaction."""
        relations = 0
        with self.db.transaction() as cur:
            ids: Dict[tuple, str] = {}
            for ent in extraction["entities"]:
                key = (ent["type"], ent["normalized"])
                ids[key] = self.upsert_entity(cur, kb_id, ent["type"], ent["name"], ent["normalized"])
                for chunk_id in ent["chunks"]:
                    cur.execute(
                        "INSERT INTO mentions VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                        (ids[key], chunk_id, document_id),
                    )
            for rel in extraction["relations"]:
                subject = ids[(rel["subject"]["type"], rel["subject"]["normalized"])]
                obj = ids[(rel["object"]["type"], rel["object"]["normalized"])]
                changed = cur.execute(
                    "INSERT INTO relations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                    (
                        stable_id("rel", subject, rel["relation"], obj, rel["chunk_id"]),
                        kb_id,
                        subject,
                        rel["relation"],
                        obj,
                        rel["chunk_id"],
                        document_id,
                        rel["evidence"],
                        rel["confidence"],
                        rel["verification"],
                        rel["extractor"],
                    ),
                ).rowcount
                relations += changed
        return {"entities": len(ids), "relations": relations}

    def remove_document(self, document_id: str) -> Dict[str, int]:
        """Remove the document's relations and mentions, then entities nothing supports any more."""
        with self.db.transaction() as cur:
            relations = cur.execute("DELETE FROM relations WHERE document_id = ?", (document_id,)).rowcount
            cur.execute("DELETE FROM mentions WHERE document_id = ?", (document_id,))
            orphans = cur.execute(
                "DELETE FROM entities WHERE id NOT IN (SELECT entity_id FROM mentions)"
                " AND id NOT IN (SELECT subject_id FROM relations) AND id NOT IN (SELECT object_id FROM relations)"
            ).rowcount
        return {"relations_removed": relations, "entities_removed": orphans}

    def relations_for_chunk(self, chunk_id: str) -> List[Dict[str, Any]]:
        rows = self.db.query(
            "SELECT r.relation, s.name AS subject, s.type AS subject_type, o.name AS object, o.type AS object_type,"
            " r.confidence, r.verification, r.evidence FROM relations r JOIN entities s ON s.id = r.subject_id"
            " JOIN entities o ON o.id = r.object_id WHERE r.chunk_id = ? ORDER BY r.relation, s.name, o.name",
            (chunk_id,),
        )
        return [dict(r) for r in rows]

    def entities(self, kb_id: str) -> List[Dict[str, Any]]:
        rows = self.db.query(
            "SELECT e.*, (SELECT COUNT(*) FROM mentions m WHERE m.entity_id = e.id) AS mentions FROM entities e"
            " WHERE kb_id = ? ORDER BY type, normalized",
            (kb_id,),
        )
        return [dict(r) for r in rows]

    def relations(self, kb_id: str) -> List[Dict[str, Any]]:
        rows = self.db.query(
            "SELECT r.id, r.relation, r.subject_id, s.name AS subject, r.object_id, o.name AS object, r.chunk_id,"
            " r.document_id, r.confidence, r.verification, r.extractor, r.evidence FROM relations r"
            " JOIN entities s ON s.id = r.subject_id JOIN entities o ON o.id = r.object_id WHERE r.kb_id = ?"
            " ORDER BY r.relation, s.name, o.name",
            (kb_id,),
        )
        return [dict(r) for r in rows]


class TraceRepo:
    """Answer traces (Stage 10 step 6): the summary columns plus the full record as JSON."""

    SUMMARY = (
        "id, kb_id, question, status, reason, error, provider, model, input_tokens, output_tokens,"
        " latency_ms, request_id, created_at"
    )

    def __init__(self, db: Database):
        self.db = db

    def save(self, trace: Dict[str, Any], max_rows: int = 5000) -> None:
        row = {k: trace.get(k) for k in self.SUMMARY.replace(" ", "").split(",")}
        row["created_at"] = row["created_at"] or now()
        row["input_tokens"] = row["input_tokens"] or 0
        row["output_tokens"] = row["output_tokens"] or 0
        row["record"] = json.dumps(trace.get("record") or {}, ensure_ascii=False, default=str)
        with self.db.transaction() as cur:
            cur.execute(
                "INSERT OR REPLACE INTO traces VALUES (:id, :kb_id, :question, :status, :reason, :error,"
                " :provider, :model, :input_tokens, :output_tokens, :latency_ms, :request_id, :created_at, :record)",
                row,
            )
            if max_rows > 0:
                cur.execute(
                    "DELETE FROM traces WHERE id NOT IN (SELECT id FROM traces ORDER BY created_at DESC, id LIMIT ?)",
                    (max_rows,),
                )

    def get(self, trace_id: str) -> Optional[Dict[str, Any]]:
        row = as_dict(self.db.one("SELECT * FROM traces WHERE id = ?", (trace_id,)))
        if row is not None:
            row["record"] = json.loads(row["record"])
        return row

    def list(
        self, kb_id: Optional[str] = None, status: Optional[str] = None, limit: int = 50, offset: int = 0
    ) -> Dict[str, Any]:
        where, params = [], []
        if kb_id is not None:
            where.append("kb_id = ?")
            params.append(kb_id)
        if status is not None:
            where.append("status = ?")
            params.append(status)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total = self.db.one(f"SELECT COUNT(*) AS n FROM traces{clause}", tuple(params))["n"]
        rows = self.db.query(
            f"SELECT {self.SUMMARY} FROM traces{clause} ORDER BY created_at DESC, id LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return {"total": total, "items": [dict(r) for r in rows]}


class Repos:
    """All repositories over one database."""

    def __init__(self, db: Database):
        self.db = db
        self.kbs = KnowledgeBaseRepo(db)
        self.documents = DocumentRepo(db)
        self.jobs = JobRepo(db)
        self.chunks = ChunkRepo(db)
        self.graph = GraphRepo(db)
        self.traces = TraceRepo(db)

    def delete_chunks(self, document_id: str) -> int:
        with self.db.transaction() as cur:
            cur.execute("DELETE FROM relations WHERE document_id = ?", (document_id,))
            cur.execute("DELETE FROM mentions WHERE document_id = ?", (document_id,))
            return cur.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,)).rowcount
