"""Metadata database (ADR-0002): SQLite now, portable SQL so Postgres can follow.

`DATABASE_URL` is `sqlite:///<path>` (relative paths are resolved from the
repository root) or `sqlite:///:memory:`. Migrations are numbered SQL scripts
applied once, in order, inside a transaction, and recorded in `schema_version`.
Only portable SQL is used: no SQLite-only types or functions.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]

MIGRATIONS: List[str] = [
    # 1: knowledge bases, documents, jobs, job history, chunks, entities, relations
    """
    CREATE TABLE knowledge_bases (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        description TEXT NOT NULL DEFAULT '',
        embedding_model TEXT NOT NULL,
        embedding_dim INTEGER NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE documents (
        id TEXT PRIMARY KEY,
        kb_id TEXT NOT NULL REFERENCES knowledge_bases(id),
        filename TEXT NOT NULL,
        media_type TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        stored_path TEXT NOT NULL,
        status TEXT NOT NULL,
        title TEXT,
        page_count INTEGER,
        chunk_count INTEGER NOT NULL DEFAULT 0,
        entity_count INTEGER NOT NULL DEFAULT 0,
        relation_count INTEGER NOT NULL DEFAULT 0,
        parser_version TEXT,
        chunker_version TEXT,
        embedding_model TEXT,
        extractor_version TEXT,
        error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE (kb_id, sha256)
    );
    CREATE TABLE jobs (
        id TEXT PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES documents(id),
        kind TEXT NOT NULL,
        status TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        error TEXT,
        metrics TEXT,
        created_at TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT
    );
    CREATE INDEX jobs_status ON jobs(status, created_at);
    CREATE TABLE job_events (
        id INTEGER PRIMARY KEY,
        job_id TEXT NOT NULL,
        document_id TEXT NOT NULL,
        at TEXT NOT NULL,
        event TEXT NOT NULL,
        detail TEXT
    );
    CREATE TABLE chunks (
        id TEXT PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES documents(id),
        kb_id TEXT NOT NULL,
        ordinal INTEGER NOT NULL,
        text TEXT NOT NULL,
        kind TEXT NOT NULL,
        page INTEGER,
        section TEXT,
        char_start INTEGER NOT NULL,
        char_end INTEGER NOT NULL,
        sha256 TEXT NOT NULL
    );
    CREATE INDEX chunks_document ON chunks(document_id, ordinal);
    CREATE TABLE entities (
        id TEXT PRIMARY KEY,
        kb_id TEXT NOT NULL,
        type TEXT NOT NULL,
        name TEXT NOT NULL,
        normalized TEXT NOT NULL,
        UNIQUE (kb_id, type, normalized)
    );
    CREATE TABLE relations (
        id TEXT PRIMARY KEY,
        kb_id TEXT NOT NULL,
        subject_id TEXT NOT NULL REFERENCES entities(id),
        relation TEXT NOT NULL,
        object_id TEXT NOT NULL REFERENCES entities(id),
        chunk_id TEXT NOT NULL REFERENCES chunks(id),
        document_id TEXT NOT NULL,
        evidence TEXT NOT NULL,
        confidence REAL NOT NULL,
        verification TEXT NOT NULL,
        extractor TEXT NOT NULL,
        UNIQUE (subject_id, relation, object_id, chunk_id)
    );
    CREATE INDEX relations_document ON relations(document_id);
    CREATE TABLE mentions (
        entity_id TEXT NOT NULL REFERENCES entities(id),
        chunk_id TEXT NOT NULL REFERENCES chunks(id),
        document_id TEXT NOT NULL,
        PRIMARY KEY (entity_id, chunk_id)
    );
    CREATE INDEX mentions_document ON mentions(document_id);
    """,
    # 2: indexes for retrieval (Stage 9): chunk -> relations -> object mentions, entity seeds
    """
    CREATE INDEX relations_chunk ON relations(chunk_id);
    CREATE INDEX mentions_entity ON mentions(entity_id);
    CREATE INDEX mentions_chunk ON mentions(chunk_id);
    CREATE INDEX documents_kb ON documents(kb_id, status);
    """,
    # 3: answer traces (Stage 10 step 6), developer-only, pruned to TRACE_MAX_ROWS
    """
    CREATE TABLE traces (
        id TEXT PRIMARY KEY,
        kb_id TEXT,
        question TEXT NOT NULL,
        status TEXT NOT NULL,
        reason TEXT,
        error TEXT,
        provider TEXT,
        model TEXT,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        latency_ms REAL,
        request_id TEXT,
        created_at TEXT NOT NULL,
        record TEXT NOT NULL
    );
    CREATE INDEX traces_created ON traces(created_at);
    CREATE INDEX traces_kb ON traces(kb_id, created_at);
    """,
    # 4: knowledge-base settings (answer defaults) and update time (Stage 11)
    """
    ALTER TABLE knowledge_bases ADD COLUMN settings TEXT NOT NULL DEFAULT '{}';
    ALTER TABLE knowledge_bases ADD COLUMN updated_at TEXT;
    UPDATE knowledge_bases SET updated_at = created_at;
    CREATE INDEX entities_kb ON entities(kb_id);
    """,
    # 5: conversations and their messages (Stage 11 step 2)
    """
    CREATE TABLE conversations (
        id TEXT PRIMARY KEY,
        kb_id TEXT NOT NULL REFERENCES knowledge_bases(id),
        title TEXT NOT NULL,
        owner TEXT,
        message_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX conversations_kb ON conversations(kb_id, updated_at);
    CREATE INDEX conversations_owner ON conversations(owner, updated_at);
    CREATE TABLE messages (
        id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL REFERENCES conversations(id),
        kb_id TEXT NOT NULL,
        question TEXT NOT NULL,
        effective_question TEXT NOT NULL,
        context_from TEXT,
        answer TEXT NOT NULL,
        status TEXT NOT NULL,
        reason TEXT,
        response TEXT NOT NULL,
        provider TEXT,
        model TEXT,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        latency_ms REAL,
        trace_id TEXT,
        created_at TEXT NOT NULL
    );
    CREATE INDEX messages_conversation ON messages(conversation_id, created_at);
    CREATE INDEX messages_kb ON messages(kb_id, created_at);
    """,
    # 6: API keys (Stage 11 step 4): only the SHA-256 of a key is stored
    """
    CREATE TABLE api_keys (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        role TEXT NOT NULL,
        key_hash TEXT NOT NULL UNIQUE,
        prefix TEXT NOT NULL,
        created_at TEXT NOT NULL,
        last_used_at TEXT,
        revoked_at TEXT
    );
    """,
    # 7: feedback on answers and the admin review queue (Stage 11 step 3)
    """
    CREATE TABLE feedback (
        id TEXT PRIMARY KEY,
        message_id TEXT NOT NULL REFERENCES messages(id),
        conversation_id TEXT NOT NULL,
        kb_id TEXT NOT NULL,
        owner TEXT,
        kind TEXT NOT NULL,
        rating TEXT,
        comment TEXT NOT NULL DEFAULT '',
        claim TEXT,
        status TEXT NOT NULL,
        review_note TEXT,
        reviewed_by TEXT,
        reviewed_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX feedback_message ON feedback(message_id);
    CREATE INDEX feedback_queue ON feedback(kind, status, created_at);
    CREATE INDEX feedback_kb ON feedback(kb_id);
    """,
    # 8: users, workspaces, sessions and the audit log (Stage 13 step 1).
    # Every knowledge base now belongs to a workspace; names are unique per workspace,
    # so one user's names reveal nothing to another. Existing knowledge bases move to
    # the "Shared" workspace and each existing API key gets a user of its own, a member
    # of "Shared", so a deployment keeps working as before until an admin moves things.
    """
    CREATE TABLE users (
        id TEXT PRIMARY KEY,
        email TEXT UNIQUE,
        name TEXT NOT NULL,
        role TEXT NOT NULL,
        password_hash TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        last_login_at TEXT,
        failed_logins INTEGER NOT NULL DEFAULT 0,
        locked_until TEXT,
        disabled_at TEXT
    );
    CREATE TABLE workspaces (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        personal_of TEXT REFERENCES users(id),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE workspace_members (
        workspace_id TEXT NOT NULL REFERENCES workspaces(id),
        user_id TEXT NOT NULL REFERENCES users(id),
        role TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (workspace_id, user_id)
    );
    CREATE INDEX workspace_members_user ON workspace_members(user_id);
    CREATE TABLE sessions (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id),
        token_hash TEXT NOT NULL UNIQUE,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        last_used_at TEXT,
        revoked_at TEXT,
        client TEXT
    );
    CREATE INDEX sessions_user ON sessions(user_id);
    CREATE TABLE audit_events (
        id TEXT PRIMARY KEY,
        at TEXT NOT NULL,
        actor_id TEXT,
        actor_kind TEXT,
        action TEXT NOT NULL,
        outcome TEXT NOT NULL,
        target_type TEXT,
        target_id TEXT,
        workspace_id TEXT,
        ip TEXT,
        request_id TEXT,
        details TEXT NOT NULL DEFAULT '{}'
    );
    CREATE INDEX audit_at ON audit_events(at);
    CREATE INDEX audit_actor ON audit_events(actor_id, at);
    CREATE INDEX audit_action ON audit_events(action, at);
    INSERT INTO workspaces (id, name, personal_of, created_at, updated_at)
        VALUES ('ws_shared', 'Shared', NULL, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);
    CREATE TABLE knowledge_bases_v8 (
        id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL REFERENCES workspaces(id),
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        embedding_model TEXT NOT NULL,
        embedding_dim INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        settings TEXT NOT NULL DEFAULT '{}',
        updated_at TEXT,
        UNIQUE (workspace_id, name)
    );
    INSERT INTO knowledge_bases_v8 (id, workspace_id, name, description, embedding_model, embedding_dim,
        created_at, settings, updated_at)
        SELECT id, 'ws_shared', name, description, embedding_model, embedding_dim, created_at, settings, updated_at
        FROM knowledge_bases;
    DROP TABLE knowledge_bases;
    ALTER TABLE knowledge_bases_v8 RENAME TO knowledge_bases;
    CREATE INDEX knowledge_bases_workspace ON knowledge_bases(workspace_id);
    ALTER TABLE api_keys ADD COLUMN user_id TEXT REFERENCES users(id);
    INSERT INTO users (id, email, name, role, created_at, updated_at)
        SELECT 'usr_' || substr(id, 5), NULL, name, role, created_at, created_at FROM api_keys;
    UPDATE api_keys SET user_id = 'usr_' || substr(id, 5);
    INSERT INTO workspace_members (workspace_id, user_id, role, created_at)
        SELECT 'ws_shared', id, CASE WHEN role = 'admin' THEN 'owner' ELSE 'editor' END, created_at FROM users;
    UPDATE conversations SET owner = 'usr_' || substr(owner, 5) WHERE owner LIKE 'key\\_%' ESCAPE '\\';
    UPDATE feedback SET owner = 'usr_' || substr(owner, 5) WHERE owner LIKE 'key\\_%' ESCAPE '\\';
    UPDATE feedback SET reviewed_by = 'usr_' || substr(reviewed_by, 5) WHERE reviewed_by LIKE 'key\\_%' ESCAPE '\\'
    """,
    # 9 (Stage 14): document versions. A new version names the document it replaces; the old
    # one is removed when the new one completes. `replaces` is kept as history, so no foreign key.
    """
    ALTER TABLE documents ADD COLUMN version INTEGER NOT NULL DEFAULT 1;
    ALTER TABLE documents ADD COLUMN replaces TEXT;
    """,
]

SHARED_WORKSPACE = "ws_shared"


def sqlite_path(url: str) -> str:
    if not url.startswith("sqlite:///"):
        raise ValueError(f"DATABASE_URL must be sqlite:///<path> for now (ADR-0002), got {url!r}")
    path = url[len("sqlite:///") :]
    if path == ":memory:":
        return path
    resolved = Path(path) if Path(path).is_absolute() else ROOT / path
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return str(resolved)


class SchemaTooNew(RuntimeError):
    """The database was migrated by a newer release than the running code."""


class Database:
    """One SQLite connection guarded by a lock (one writer, like the graph store)."""

    def __init__(self, url: str):
        self.url = url
        self._conn = sqlite3.connect(sqlite_path(url), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.RLock()
        self.migrate()

    def migrate(self) -> int:
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, applied_at TEXT)"
            )
            current = self._conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version").fetchone()[0]
            if current > len(MIGRATIONS):
                # Data from a newer release: this code would misread it. Roll back by restoring the backup
                # taken before the upgrade, or deploy the newer release again (docs/DEPLOYMENT.md, Stage 16).
                raise SchemaTooNew(
                    f"database schema {current} is newer than this release (schema {len(MIGRATIONS)}): "
                    "restore the backup taken before the upgrade, or deploy the newer release"
                )
            if current == len(MIGRATIONS):
                return len(MIGRATIONS)
            # A migration may rebuild a table (SQLite cannot drop a constraint in place). The documented
            # procedure: foreign keys off outside the transaction, rebuild, check every reference, commit.
            self._conn.execute("PRAGMA foreign_keys = OFF")
            try:
                for version, script in enumerate(MIGRATIONS, start=1):
                    if version <= current:
                        continue
                    with self.transaction() as cur:
                        for statement in filter(None, (s.strip() for s in script.split(";"))):
                            cur.execute(statement)
                        broken = cur.execute("PRAGMA foreign_key_check").fetchall()
                        if broken:
                            raise RuntimeError(f"migration {version} left broken references: {broken[:5]}")
                        cur.execute(
                            "INSERT INTO schema_version VALUES (?, ?)",
                            (version, datetime.now(timezone.utc).isoformat()),
                        )
            finally:
                self._conn.execute("PRAGMA foreign_keys = ON")
            return len(MIGRATIONS)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN")
            try:
                yield cur
            except BaseException:
                cur.execute("ROLLBACK")
                raise
            else:
                cur.execute("COMMIT")

    def query(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def one(self, sql: str, params: Sequence[Any] = ()) -> Optional[sqlite3.Row]:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._lock:
            return self._conn.execute(sql, params).rowcount

    def schema_version(self) -> int:
        return self.one("SELECT COALESCE(MAX(version), 0) AS v FROM schema_version")["v"]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
