"""Repositories over the metadata database (ADR-0002). Callers never write SQL."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from app.storage.db import SHARED_WORKSPACE, Database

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


def within(column: str, ids: Optional[Iterable[str]], where: List[str], params: List[Any]) -> None:
    """Add "column IN (ids)" to a WHERE list; None adds nothing, an empty list matches nothing."""
    if ids is None:
        return
    ids = list(ids)
    if not ids:
        where.append("1 = 0")
        return
    where.append(f"{column} IN ({', '.join('?' * len(ids))})")
    params.extend(ids)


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
        workspace_id: str = SHARED_WORKSPACE,
    ) -> Dict[str, Any]:
        stamp = now()
        kb = {
            "id": new_id("kb"),
            "workspace_id": workspace_id,
            "name": name,
            "description": description,
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
            "created_at": stamp,
            "settings": json.dumps(settings or {}, sort_keys=True),
            "updated_at": stamp,
        }
        self.db.execute(
            "INSERT INTO knowledge_bases (id, workspace_id, name, description, embedding_model, embedding_dim,"
            " created_at, settings, updated_at) VALUES (:id, :workspace_id, :name, :description, :embedding_model,"
            " :embedding_dim, :created_at, :settings, :updated_at)",
            kb,
        )
        return self.get(kb["id"])

    def get(self, kb_id: str) -> Optional[Dict[str, Any]]:
        return self._row(self.db.one("SELECT * FROM knowledge_bases WHERE id = ?", (kb_id,)))

    def by_name(self, name: str, workspace_id: str = SHARED_WORKSPACE) -> Optional[Dict[str, Any]]:
        return self._row(
            self.db.one("SELECT * FROM knowledge_bases WHERE workspace_id = ? AND name = ?", (workspace_id, name))
        )

    @staticmethod
    def _scope(workspace_ids: Optional[Iterable[str]]) -> tuple:
        """WHERE clause for "these workspaces only"; None means every workspace."""
        if workspace_ids is None:
            return "", ()
        ids = tuple(workspace_ids)
        if not ids:
            return " WHERE 1 = 0", ()
        return f" WHERE workspace_id IN ({', '.join('?' * len(ids))})", ids

    def list(
        self, limit: Optional[int] = None, offset: int = 0, workspace_ids: Optional[Iterable[str]] = None
    ) -> List[Dict[str, Any]]:
        where, params = self._scope(workspace_ids)
        sql = f"SELECT * FROM knowledge_bases{where} ORDER BY created_at, rowid"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params = params + (limit, offset)
        return [self._row(r) for r in self.db.query(sql, params)]

    def count(self, workspace_ids: Optional[Iterable[str]] = None) -> int:
        where, params = self._scope(workspace_ids)
        return self.db.one(f"SELECT COUNT(*) AS n FROM knowledge_bases{where}", params)["n"]

    def ids_in(self, workspace_ids: Iterable[str]) -> List[str]:
        where, params = self._scope(workspace_ids)
        return [r["id"] for r in self.db.query(f"SELECT id FROM knowledge_bases{where}", params)]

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
            feedback = cur.execute("DELETE FROM feedback WHERE kb_id = ?", (kb_id,)).rowcount
            messages = cur.execute("DELETE FROM messages WHERE kb_id = ?", (kb_id,)).rowcount
            conversations = cur.execute("DELETE FROM conversations WHERE kb_id = ?", (kb_id,)).rowcount
            cur.execute("DELETE FROM knowledge_bases WHERE id = ?", (kb_id,))
        return {
            "entities_removed": entities,
            "traces_removed": traces,
            "conversations_removed": conversations,
            "messages_removed": messages,
            "feedback_removed": feedback,
        }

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
            "version": 1,
            "replaces": None,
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
            rows = self.db.query("SELECT * FROM documents WHERE kb_id = ? ORDER BY created_at, rowid", (kb_id,))
        else:
            rows = self.db.query("SELECT * FROM documents ORDER BY created_at, rowid")
        return [dict(r) for r in rows]

    def page(
        self,
        kb_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        kb_ids: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        where, params = [], []
        if kb_id:
            where.append("kb_id = ?")
            params.append(kb_id)
        within("kb_id", kb_ids, where, params)
        if status:
            where.append("status = ?")
            params.append(status)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total = self.db.one(f"SELECT COUNT(*) AS n FROM documents{clause}", tuple(params))["n"]
        rows = self.db.query(
            f"SELECT * FROM documents{clause} ORDER BY created_at, rowid LIMIT ? OFFSET ?", (*params, limit, offset)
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
        rows = self.db.query("SELECT * FROM jobs WHERE document_id = ? ORDER BY created_at, rowid", (document_id,))
        out = [dict(r) for r in rows]
        for job in out:
            job["metrics"] = json.loads(job["metrics"]) if job["metrics"] else None
        return out

    def claim_next(self) -> Optional[Dict[str, Any]]:
        """Atomically move the oldest pending job to processing."""
        with self.db.transaction() as cur:
            row = cur.execute(
                "SELECT * FROM jobs WHERE status = 'pending' ORDER BY created_at, rowid LIMIT 1"
            ).fetchone()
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
                    "DELETE FROM traces WHERE id NOT IN"
                    " (SELECT id FROM traces ORDER BY created_at DESC, rowid DESC LIMIT ?)",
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
            f"SELECT {self.SUMMARY} FROM traces{clause} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return {"total": total, "items": [dict(r) for r in rows]}


class ConversationRepo:
    """Conversations and their messages (Stage 11). A message is one question with its checked answer."""

    def __init__(self, db: Database):
        self.db = db

    def create(self, kb_id: str, title: str, owner: Optional[str] = None) -> Dict[str, Any]:
        stamp = now()
        row = {
            "id": new_id("conv"),
            "kb_id": kb_id,
            "title": title,
            "owner": owner,
            "message_count": 0,
            "created_at": stamp,
            "updated_at": stamp,
        }
        self.db.execute(
            "INSERT INTO conversations VALUES (:id, :kb_id, :title, :owner, :message_count, :created_at, :updated_at)",
            row,
        )
        return row

    def get(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one("SELECT * FROM conversations WHERE id = ?", (conversation_id,)))

    def list(
        self,
        kb_id: Optional[str] = None,
        owner: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        kb_ids: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        where, params = [], []
        if kb_id is not None:
            where.append("kb_id = ?")
            params.append(kb_id)
        within("kb_id", kb_ids, where, params)
        if owner is not None:
            where.append("owner = ?")
            params.append(owner)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total = self.db.one(f"SELECT COUNT(*) AS n FROM conversations{clause}", tuple(params))["n"]
        rows = self.db.query(
            f"SELECT * FROM conversations{clause} ORDER BY updated_at DESC, rowid DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return {"total": total, "items": [dict(r) for r in rows]}

    def rename(self, conversation_id: str, title: str) -> Optional[Dict[str, Any]]:
        self.db.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?", (title, now(), conversation_id)
        )
        return self.get(conversation_id)

    def delete(self, conversation_id: str) -> int:
        with self.db.transaction() as cur:
            cur.execute("DELETE FROM feedback WHERE conversation_id = ?", (conversation_id,))
            removed = cur.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,)).rowcount
            cur.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return removed

    def add_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        row = {
            "id": new_id("msg"),
            "created_at": now(),
            "context_from": None,
            "reason": None,
            "provider": None,
            "model": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": None,
            "trace_id": None,
            **message,
        }
        row["response"] = json.dumps(row.get("response") or {}, ensure_ascii=False, default=str)
        with self.db.transaction() as cur:
            cur.execute(
                "INSERT INTO messages (id, conversation_id, kb_id, question, effective_question, context_from,"
                " answer, status, reason, response, provider, model, input_tokens, output_tokens, latency_ms,"
                " trace_id, created_at) VALUES (:id, :conversation_id, :kb_id, :question, :effective_question,"
                " :context_from, :answer, :status, :reason, :response, :provider, :model, :input_tokens,"
                " :output_tokens, :latency_ms, :trace_id, :created_at)",
                row,
            )
            cur.execute(
                "UPDATE conversations SET message_count = message_count + 1, updated_at = ? WHERE id = ?",
                (row["created_at"], row["conversation_id"]),
            )
        return self.message(row["id"])

    @staticmethod
    def _message(row: Any) -> Optional[Dict[str, Any]]:
        msg = as_dict(row)
        if msg is not None:
            msg["response"] = json.loads(msg["response"])
        return msg

    def message(self, message_id: str) -> Optional[Dict[str, Any]]:
        return self._message(self.db.one("SELECT * FROM messages WHERE id = ?", (message_id,)))

    def messages(self, conversation_id: str, limit: int = 100, offset: int = 0) -> Dict[str, Any]:
        total = self.db.one("SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ?", (conversation_id,))["n"]
        rows = self.db.query(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at, rowid LIMIT ? OFFSET ?",
            (conversation_id, limit, offset),
        )
        return {"total": total, "items": [self._message(r) for r in rows]}

    def history(
        self,
        owner: Optional[str] = None,
        kb_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        kb_ids: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Messages across conversations, newest first; `owner` None means everyone's."""
        where, params = [], []
        within("m.kb_id", kb_ids, where, params)
        if owner is not None:
            where.append("c.owner = ?")
            params.append(owner)
        if kb_id is not None:
            where.append("m.kb_id = ?")
            params.append(kb_id)
        if status is not None:
            where.append("m.status = ?")
            params.append(status)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        base = f"FROM messages m JOIN conversations c ON c.id = m.conversation_id{clause}"
        total = self.db.one(f"SELECT COUNT(*) AS n {base}", tuple(params))["n"]
        rows = self.db.query(
            f"SELECT m.*, c.title AS conversation_title, c.owner AS owner {base}"
            " ORDER BY m.created_at DESC, m.rowid DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return {"total": total, "items": [self._message(r) for r in rows]}

    def owner_of(self, message_id: str) -> Optional[Dict[str, Any]]:
        row = self.db.one(
            "SELECT m.id, m.conversation_id, m.kb_id, c.owner FROM messages m"
            " JOIN conversations c ON c.id = m.conversation_id WHERE m.id = ?",
            (message_id,),
        )
        return as_dict(row)

    def recent_questions(self, conversation_id: str, limit: int = 5) -> List[Dict[str, Any]]:
        """The latest user questions, newest first (follow-up context reads questions, never answers)."""
        rows = self.db.query(
            "SELECT id, question FROM messages WHERE conversation_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (conversation_id, limit),
        )
        return [dict(r) for r in rows]


class ApiKeyRepo:
    """API keys: the key itself is shown once at creation; only its SHA-256 is stored."""

    PUBLIC = "id, name, role, user_id, prefix, created_at, last_used_at, revoked_at"

    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def digest(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def create(self, name: str, role: str, key: str, user_id: Optional[str] = None) -> Dict[str, Any]:
        row = {
            "id": new_id("key"),
            "name": name,
            "role": role,
            "user_id": user_id,
            "key_hash": self.digest(key),
            "prefix": key[:12],
            "created_at": now(),
        }
        self.db.execute(
            "INSERT INTO api_keys (id, name, role, user_id, key_hash, prefix, created_at)"
            " VALUES (:id, :name, :role, :user_id, :key_hash, :prefix, :created_at)",
            row,
        )
        return self.get(row["id"])

    def get(self, key_id: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one(f"SELECT {self.PUBLIC} FROM api_keys WHERE id = ?", (key_id,)))

    def by_key(self, key: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one(f"SELECT {self.PUBLIC} FROM api_keys WHERE key_hash = ?", (self.digest(key),)))

    def list(self, limit: int = 100, offset: int = 0, user_id: Optional[str] = None) -> Dict[str, Any]:
        where, params = ("", ()) if user_id is None else (" WHERE user_id = ?", (user_id,))
        total = self.db.one(f"SELECT COUNT(*) AS n FROM api_keys{where}", params)["n"]
        rows = self.db.query(
            f"SELECT {self.PUBLIC} FROM api_keys{where} ORDER BY created_at, rowid LIMIT ? OFFSET ?",
            params + (limit, offset),
        )
        return {"total": total, "items": [dict(r) for r in rows]}

    def revoke_for_user(self, user_id: str) -> int:
        return self.db.execute(
            "UPDATE api_keys SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL", (now(), user_id)
        )

    def touch(self, key_id: str, stamp: str) -> None:
        self.db.execute("UPDATE api_keys SET last_used_at = ? WHERE id = ?", (stamp, key_id))

    def revoke(self, key_id: str) -> Optional[Dict[str, Any]]:
        self.db.execute("UPDATE api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL", (now(), key_id))
        return self.get(key_id)


class FeedbackRepo:
    """Ratings and "unsupported answer" reports on messages, and their review."""

    def __init__(self, db: Database):
        self.db = db

    def get(self, feedback_id: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one("SELECT * FROM feedback WHERE id = ?", (feedback_id,)))

    def for_message(self, message_id: str, owner: Optional[str] = None) -> List[Dict[str, Any]]:
        sql, params = "SELECT * FROM feedback WHERE message_id = ?", [message_id]
        if owner is not None:
            sql += " AND owner IS ?"
            params.append(owner)
        return [dict(r) for r in self.db.query(sql + " ORDER BY created_at, rowid", tuple(params))]

    def rate(self, message: Dict[str, Any], owner: Optional[str], rating: str, comment: str) -> Dict[str, Any]:
        """One rating per caller and message: a second rating replaces the first."""
        stamp = now()
        with self.db.transaction() as cur:
            existing = cur.execute(
                "SELECT id FROM feedback WHERE message_id = ? AND owner IS ? AND kind = 'rating'",
                (message["id"], owner),
            ).fetchone()
            if existing:
                cur.execute(
                    "UPDATE feedback SET rating = ?, comment = ?, updated_at = ? WHERE id = ?",
                    (rating, comment, stamp, existing["id"]),
                )
                feedback_id = existing["id"]
            else:
                feedback_id = new_id("fb")
                cur.execute(
                    "INSERT INTO feedback (id, message_id, conversation_id, kb_id, owner, kind, rating, comment,"
                    " status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'rating', ?, ?, 'recorded', ?, ?)",
                    (feedback_id, message["id"], message["conversation_id"], message["kb_id"], owner, rating,
                     comment, stamp, stamp),
                )  # fmt: skip
        return self.get(feedback_id)

    def report(
        self, message: Dict[str, Any], owner: Optional[str], comment: str, claim: Optional[str]
    ) -> Dict[str, Any]:
        stamp = now()
        row = {
            "id": new_id("fb"),
            "message_id": message["id"],
            "conversation_id": message["conversation_id"],
            "kb_id": message["kb_id"],
            "owner": owner,
            "comment": comment,
            "claim": claim,
            "stamp": stamp,
        }
        self.db.execute(
            "INSERT INTO feedback (id, message_id, conversation_id, kb_id, owner, kind, comment, claim, status,"
            " created_at, updated_at) VALUES (:id, :message_id, :conversation_id, :kb_id, :owner, 'unsupported',"
            " :comment, :claim, 'open', :stamp, :stamp)",
            row,
        )
        return self.get(row["id"])

    def open_report(self, message_id: str, owner: Optional[str]) -> Optional[Dict[str, Any]]:
        return as_dict(
            self.db.one(
                "SELECT * FROM feedback WHERE message_id = ? AND owner IS ? AND kind = 'unsupported'"
                " AND status = 'open'",
                (message_id, owner),
            )
        )

    def queue(
        self,
        kind: Optional[str] = None,
        status: Optional[str] = None,
        kb_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        where, params = [], []
        for column, value in (("f.kind", kind), ("f.status", status), ("f.kb_id", kb_id)):
            if value is not None:
                where.append(f"{column} = ?")
                params.append(value)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        base = f"FROM feedback f JOIN messages m ON m.id = f.message_id{clause}"
        total = self.db.one(f"SELECT COUNT(*) AS n {base}", tuple(params))["n"]
        rows = self.db.query(
            "SELECT f.*, m.question, m.answer, m.status AS answer_status, m.reason AS answer_reason, m.trace_id,"
            f" m.response {base} ORDER BY f.created_at DESC, f.rowid DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        items = []
        for r in rows:
            item = dict(r)
            response = json.loads(item.pop("response") or "{}")
            item["citations"] = response.get("citations") or []
            item["uncertain"] = response.get("uncertain") or []
            items.append(item)
        return {"total": total, "items": items}

    def summary(self) -> Dict[str, Any]:
        rows = self.db.query(
            "SELECT kind, status, rating, COUNT(*) AS n FROM feedback GROUP BY kind, status, rating ORDER BY 1, 2, 3"
        )
        out: Dict[str, Any] = {"ratings": {"up": 0, "down": 0}, "reports": {"open": 0, "reviewed": 0, "dismissed": 0}}
        for r in rows:
            if r["kind"] == "rating" and r["rating"] in out["ratings"]:
                out["ratings"][r["rating"]] += r["n"]
            elif r["kind"] == "unsupported":
                out["reports"][r["status"]] = out["reports"].get(r["status"], 0) + r["n"]
        return out

    def review(self, feedback_id: str, status: str, note: str, reviewer: str) -> Optional[Dict[str, Any]]:
        stamp = now()
        self.db.execute(
            "UPDATE feedback SET status = ?, review_note = ?, reviewed_by = ?, reviewed_at = ?, updated_at = ?"
            " WHERE id = ?",
            (status, note, reviewer, stamp, stamp, feedback_id),
        )
        return self.get(feedback_id)


WORKSPACE_ROLES = ("viewer", "editor", "owner")  # each includes the ones before it


class UserRepo:
    """People and service accounts. The password hash never leaves this repository."""

    PUBLIC = "id, email, name, role, created_at, updated_at, last_login_at, disabled_at"

    def __init__(self, db: Database):
        self.db = db

    def create(
        self, name: str, role: str, email: Optional[str] = None, password_hash: Optional[str] = None
    ) -> Dict[str, Any]:
        stamp = now()
        row = {
            "id": new_id("usr"),
            "email": email.lower() if email else None,
            "name": name,
            "role": role,
            "password_hash": password_hash,
            "created_at": stamp,
            "updated_at": stamp,
        }
        self.db.execute(
            "INSERT INTO users (id, email, name, role, password_hash, created_at, updated_at)"
            " VALUES (:id, :email, :name, :role, :password_hash, :created_at, :updated_at)",
            row,
        )
        return self.get(row["id"])

    def get(self, user_id: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one(f"SELECT {self.PUBLIC} FROM users WHERE id = ?", (user_id,)))

    def credentials(self, email: str) -> Optional[Dict[str, Any]]:
        """The row for sign-in, including the password hash and the lockout counters."""
        return as_dict(self.db.one("SELECT * FROM users WHERE email = ?", (email.lower(),)))

    def by_email(self, email: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one(f"SELECT {self.PUBLIC} FROM users WHERE email = ?", (email.lower(),)))

    def count(self, with_password: bool = False) -> int:
        where = " WHERE password_hash IS NOT NULL" if with_password else ""
        return self.db.one(f"SELECT COUNT(*) AS n FROM users{where}")["n"]

    def admins(self) -> int:
        return self.db.one("SELECT COUNT(*) AS n FROM users WHERE role = 'admin' AND disabled_at IS NULL")["n"]

    def list(self, limit: int = 100, offset: int = 0) -> Dict[str, Any]:
        total = self.db.one("SELECT COUNT(*) AS n FROM users")["n"]
        rows = self.db.query(
            f"SELECT {self.PUBLIC} FROM users ORDER BY created_at, rowid LIMIT ? OFFSET ?", (limit, offset)
        )
        return {"total": total, "items": [dict(r) for r in rows]}

    def update(self, user_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        if "email" in fields and fields["email"]:
            fields["email"] = fields["email"].lower()
        fields["updated_at"] = now()
        sets = ", ".join(f"{k} = :{k}" for k in fields)
        self.db.execute(f"UPDATE users SET {sets} WHERE id = :id", {**fields, "id": user_id})
        return self.get(user_id)

    def login_failed(self, user_id: str, locked_until: Optional[str]) -> int:
        """Count a failed sign-in; returns the count. A lock is set by the caller's policy."""
        self.db.execute(
            "UPDATE users SET failed_logins = failed_logins + 1, locked_until = COALESCE(?, locked_until) WHERE id = ?",
            (locked_until, user_id),
        )
        return self.db.one("SELECT failed_logins FROM users WHERE id = ?", (user_id,))["failed_logins"]

    def login_succeeded(self, user_id: str) -> None:
        self.db.execute(
            "UPDATE users SET failed_logins = 0, locked_until = NULL, last_login_at = ? WHERE id = ?", (now(), user_id)
        )


class WorkspaceRepo:
    """Workspaces and their members. A member's role: viewer < editor < owner."""

    def __init__(self, db: Database):
        self.db = db

    def create(self, name: str, owner_id: Optional[str], personal: bool = False) -> Dict[str, Any]:
        stamp = now()
        ws = {
            "id": new_id("ws"),
            "name": name,
            "personal_of": owner_id if personal else None,
            "created_at": stamp,
            "updated_at": stamp,
        }
        with self.db.transaction() as cur:
            cur.execute(
                "INSERT INTO workspaces (id, name, personal_of, created_at, updated_at)"
                " VALUES (:id, :name, :personal_of, :created_at, :updated_at)",
                ws,
            )
            if owner_id:
                cur.execute(
                    "INSERT INTO workspace_members (workspace_id, user_id, role, created_at) VALUES (?, ?, 'owner', ?)",
                    (ws["id"], owner_id, stamp),
                )
        return self.get(ws["id"])

    def get(self, workspace_id: str) -> Optional[Dict[str, Any]]:
        return as_dict(self.db.one("SELECT * FROM workspaces WHERE id = ?", (workspace_id,)))

    def list(self, limit: int = 100, offset: int = 0) -> Dict[str, Any]:
        total = self.db.one("SELECT COUNT(*) AS n FROM workspaces")["n"]
        rows = self.db.query(
            "SELECT w.*, (SELECT COUNT(*) FROM workspace_members m WHERE m.workspace_id = w.id) AS members,"
            " (SELECT COUNT(*) FROM knowledge_bases k WHERE k.workspace_id = w.id) AS knowledge_bases"
            " FROM workspaces w ORDER BY w.created_at, w.rowid LIMIT ? OFFSET ?",
            (limit, offset),
        )
        return {"total": total, "items": [dict(r) for r in rows]}

    def for_user(self, user_id: str) -> List[Dict[str, Any]]:
        """The user's workspaces with their role in each, personal first."""
        rows = self.db.query(
            "SELECT w.*, m.role,"
            " (SELECT COUNT(*) FROM workspace_members x WHERE x.workspace_id = w.id) AS members,"
            " (SELECT COUNT(*) FROM knowledge_bases k WHERE k.workspace_id = w.id) AS knowledge_bases"
            " FROM workspace_members m JOIN workspaces w ON w.id = m.workspace_id WHERE m.user_id = ?"
            " ORDER BY CASE WHEN w.personal_of = ? THEN 0 ELSE 1 END, w.created_at, w.rowid",
            (user_id, user_id),
        )
        return [dict(r) for r in rows]

    def roles(self, user_id: str) -> Dict[str, str]:
        rows = self.db.query("SELECT workspace_id, role FROM workspace_members WHERE user_id = ?", (user_id,))
        return {r["workspace_id"]: r["role"] for r in rows}

    def personal(self, user_id: str) -> Optional[Dict[str, Any]]:
        return as_dict(
            self.db.one("SELECT * FROM workspaces WHERE personal_of = ? ORDER BY created_at LIMIT 1", (user_id,))
        )

    def rename(self, workspace_id: str, name: str) -> Optional[Dict[str, Any]]:
        self.db.execute("UPDATE workspaces SET name = ?, updated_at = ? WHERE id = ?", (name, now(), workspace_id))
        return self.get(workspace_id)

    def delete(self, workspace_id: str) -> None:
        with self.db.transaction() as cur:
            cur.execute("DELETE FROM workspace_members WHERE workspace_id = ?", (workspace_id,))
            cur.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))

    def members(self, workspace_id: str) -> List[Dict[str, Any]]:
        rows = self.db.query(
            "SELECT m.user_id, m.role, m.created_at, u.name, u.email, u.disabled_at FROM workspace_members m"
            " JOIN users u ON u.id = m.user_id WHERE m.workspace_id = ?"
            " ORDER BY CASE m.role WHEN 'owner' THEN 0 WHEN 'editor' THEN 1 ELSE 2 END, m.created_at, m.rowid",
            (workspace_id,),
        )
        return [dict(r) for r in rows]

    def member_role(self, workspace_id: str, user_id: str) -> Optional[str]:
        row = self.db.one(
            "SELECT role FROM workspace_members WHERE workspace_id = ? AND user_id = ?", (workspace_id, user_id)
        )
        return row["role"] if row else None

    def set_member(self, workspace_id: str, user_id: str, role: str) -> None:
        if self.member_role(workspace_id, user_id) is None:
            self.db.execute(
                "INSERT INTO workspace_members (workspace_id, user_id, role, created_at) VALUES (?, ?, ?, ?)",
                (workspace_id, user_id, role, now()),
            )
        else:
            self.db.execute(
                "UPDATE workspace_members SET role = ? WHERE workspace_id = ? AND user_id = ?",
                (role, workspace_id, user_id),
            )

    def remove_member(self, workspace_id: str, user_id: str) -> int:
        return self.db.execute(
            "DELETE FROM workspace_members WHERE workspace_id = ? AND user_id = ?", (workspace_id, user_id)
        )

    def owners(self, workspace_id: str) -> int:
        return self.db.one(
            "SELECT COUNT(*) AS n FROM workspace_members WHERE workspace_id = ? AND role = 'owner'", (workspace_id,)
        )["n"]


class SessionRepo:
    """Sign-in sessions. The token is shown once; only its SHA-256 is stored."""

    PUBLIC = "id, user_id, created_at, expires_at, last_used_at, revoked_at, client"

    def __init__(self, db: Database):
        self.db = db

    def create(self, user_id: str, token: str, expires_at: str, client: Optional[str] = None) -> Dict[str, Any]:
        row = {
            "id": new_id("ses"),
            "user_id": user_id,
            "token_hash": ApiKeyRepo.digest(token),
            "created_at": now(),
            "expires_at": expires_at,
            "client": (client or "")[:200] or None,
        }
        self.db.execute(
            "INSERT INTO sessions (id, user_id, token_hash, created_at, expires_at, client)"
            " VALUES (:id, :user_id, :token_hash, :created_at, :expires_at, :client)",
            row,
        )
        return as_dict(self.db.one(f"SELECT {self.PUBLIC} FROM sessions WHERE id = ?", (row["id"],)))

    def by_token(self, token: str) -> Optional[Dict[str, Any]]:
        return as_dict(
            self.db.one(f"SELECT {self.PUBLIC} FROM sessions WHERE token_hash = ?", (ApiKeyRepo.digest(token),))
        )

    def touch(self, session_id: str, stamp: str) -> None:
        self.db.execute("UPDATE sessions SET last_used_at = ? WHERE id = ?", (stamp, session_id))

    def revoke(self, session_id: str) -> int:
        return self.db.execute(
            "UPDATE sessions SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL", (now(), session_id)
        )

    def revoke_for_user(self, user_id: str) -> int:
        return self.db.execute(
            "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL", (now(), user_id)
        )

    def purge(self, before: str) -> int:
        """Delete sessions that expired or were revoked before `before`."""
        return self.db.execute(
            "DELETE FROM sessions WHERE expires_at < ? OR (revoked_at IS NOT NULL AND revoked_at < ?)", (before, before)
        )


class AuditRepo:
    """Security events: who did what to which thing, and whether it was allowed. Never the content."""

    def __init__(self, db: Database):
        self.db = db

    def log(
        self,
        action: str,
        outcome: str = "ok",
        actor_id: Optional[str] = None,
        actor_kind: Optional[str] = None,
        target_type: Optional[str] = None,
        target_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        ip: Optional[str] = None,
        request_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        row = {
            "id": new_id("aud"),
            "at": now(),
            "actor_id": actor_id,
            "actor_kind": actor_kind,
            "action": action,
            "outcome": outcome,
            "target_type": target_type,
            "target_id": target_id,
            "workspace_id": workspace_id,
            "ip": ip,
            "request_id": request_id,
            "details": json.dumps(details or {}, sort_keys=True, default=str),
        }
        self.db.execute(
            "INSERT INTO audit_events (id, at, actor_id, actor_kind, action, outcome, target_type, target_id,"
            " workspace_id, ip, request_id, details) VALUES (:id, :at, :actor_id, :actor_kind, :action, :outcome,"
            " :target_type, :target_id, :workspace_id, :ip, :request_id, :details)",
            row,
        )
        return {**row, "details": details or {}}

    def list(
        self,
        action: Optional[str] = None,
        actor_id: Optional[str] = None,
        outcome: Optional[str] = None,
        since: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        clauses, params = [], []
        if action:
            clauses.append("(action = ? OR action LIKE ?)")
            params += [action, action + ".%"]
        for column, value in (("actor_id", actor_id), ("outcome", outcome)):
            if value:
                clauses.append(f"{column} = ?")
                params.append(value)
        if since:
            clauses.append("at >= ?")
            params.append(since)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        total = self.db.one(f"SELECT COUNT(*) AS n FROM audit_events{where}", params)["n"]
        rows = self.db.query(
            f"SELECT * FROM audit_events{where} ORDER BY at DESC, rowid DESC LIMIT ? OFFSET ?", params + [limit, offset]
        )
        items = []
        for r in rows:
            item = dict(r)
            item["details"] = json.loads(item["details"] or "{}")
            items.append(item)
        return {"total": total, "items": items}

    def purge(self, before: str) -> int:
        return self.db.execute("DELETE FROM audit_events WHERE at < ?", (before,))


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
        self.conversations = ConversationRepo(db)
        self.api_keys = ApiKeyRepo(db)
        self.feedback = FeedbackRepo(db)
        self.users = UserRepo(db)
        self.workspaces = WorkspaceRepo(db)
        self.sessions = SessionRepo(db)
        self.audit = AuditRepo(db)

    def delete_chunks(self, document_id: str) -> int:
        with self.db.transaction() as cur:
            cur.execute("DELETE FROM relations WHERE document_id = ?", (document_id,))
            cur.execute("DELETE FROM mentions WHERE document_id = ?", (document_id,))
            return cur.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,)).rowcount
