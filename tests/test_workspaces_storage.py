"""Stage 13 step 1: users, workspaces, sessions and the audit log in the metadata database."""

from __future__ import annotations

import sqlite3

import pytest

from app.storage.db import MIGRATIONS, SHARED_WORKSPACE, Database
from app.storage.repos import Repos


def _schema_7(path):
    conn = sqlite3.connect(path)
    for script in MIGRATIONS[:7]:
        for statement in filter(None, (s.strip() for s in script.split(";"))):
            conn.execute(statement)
    conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, applied_at TEXT)")
    conn.executemany("INSERT INTO schema_version VALUES (?, 'x')", [(v,) for v in range(1, 8)])
    conn.execute(
        "INSERT INTO knowledge_bases (id, name, description, embedding_model, embedding_dim, created_at, settings,"
        " updated_at) VALUES ('kb_1', 'ops', '', 'm', 8, '2026-01-01', '{\"top_k\": 3}', '2026-01-02')"
    )
    conn.execute(
        "INSERT INTO documents (id, kb_id, filename, media_type, size_bytes, sha256, stored_path, status, created_at,"
        " updated_at) VALUES ('doc_1', 'kb_1', 'a.txt', 'text/plain', 3, 'h', '', 'completed', 't', 't')"
    )
    conn.execute(
        "INSERT INTO api_keys (id, name, role, key_hash, prefix, created_at)"
        " VALUES ('key_00aa', 'alice', 'user', 'hash-a', 'hrr_a', '2026-01-03')"
    )
    conn.execute(
        "INSERT INTO api_keys (id, name, role, key_hash, prefix, created_at)"
        " VALUES ('key_00bb', 'root', 'admin', 'hash-b', 'hrr_b', '2026-01-03')"
    )
    conn.execute(
        "INSERT INTO conversations (id, kb_id, title, owner, created_at, updated_at)"
        " VALUES ('conv_1', 'kb_1', 't', 'key_00aa', 't', 't')"
    )
    conn.execute(
        "INSERT INTO conversations (id, kb_id, title, owner, created_at, updated_at)"
        " VALUES ('conv_2', 'kb_1', 't', 'anonymous', 't', 't')"
    )
    conn.commit()
    conn.close()


def test_migration_8_keeps_existing_data_shared(tmp_path):
    path = tmp_path / "v7.sqlite3"
    _schema_7(path)
    db = Database(f"sqlite:///{path.as_posix()}")
    assert db.schema_version() == len(MIGRATIONS) == 8
    repos = Repos(db)

    kb = repos.kbs.get("kb_1")
    assert kb["workspace_id"] == SHARED_WORKSPACE and kb["settings"] == {"top_k": 3}
    assert kb["updated_at"] == "2026-01-02"
    assert repos.documents.get("doc_1")["kb_id"] == "kb_1"
    assert db.query("PRAGMA foreign_key_check") == []

    # each key has a user of its own, member of Shared; admins own it
    alice = repos.users.get("usr_00aa")
    assert alice["name"] == "alice" and alice["role"] == "user" and alice["email"] is None
    assert repos.api_keys.get("key_00aa")["user_id"] == "usr_00aa"
    assert repos.workspaces.member_role(SHARED_WORKSPACE, "usr_00aa") == "editor"
    assert repos.workspaces.member_role(SHARED_WORKSPACE, "usr_00bb") == "owner"

    # conversations follow the key's new user; others keep their owner
    assert repos.conversations.get("conv_1")["owner"] == "usr_00aa"
    assert repos.conversations.get("conv_2")["owner"] == "anonymous"

    # foreign keys are on again after the migration
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO documents (id, kb_id, filename, media_type, size_bytes, sha256, stored_path, status,"
            " created_at, updated_at) VALUES ('doc_x', 'kb_missing', 'a', 'b', 1, 'h', '', 'pending', 't', 't')"
        )
    db.close()
    reopened = Database(f"sqlite:///{path.as_posix()}")
    assert reopened.schema_version() == 8


def test_names_are_unique_per_workspace():
    repos = Repos(Database("sqlite:///:memory:"))
    owner = repos.users.create("Ana", "user", "ana@example.com", "x")
    ws = repos.workspaces.create("Ana's workspace", owner["id"], personal=True)
    a = repos.kbs.create("notes", "m", 4)
    b = repos.kbs.create("notes", "m", 4, workspace_id=ws["id"])
    assert a["id"] != b["id"]
    assert repos.kbs.by_name("notes")["id"] == a["id"]
    assert repos.kbs.by_name("notes", ws["id"])["id"] == b["id"]
    with pytest.raises(sqlite3.IntegrityError):
        repos.kbs.create("notes", "m", 4, workspace_id=ws["id"])
    assert [k["id"] for k in repos.kbs.list(workspace_ids=[ws["id"]])] == [b["id"]]
    assert repos.kbs.list(workspace_ids=[]) == [] and repos.kbs.count(workspace_ids=[]) == 0
    assert repos.kbs.count() == 2 and repos.kbs.ids_in([SHARED_WORKSPACE]) == [a["id"]]


def test_users_workspaces_members():
    repos = Repos(Database("sqlite:///:memory:"))
    ana = repos.users.create("Ana", "admin", "Ana@Example.com", "hash")
    ben = repos.users.create("Ben", "user", "ben@example.com", "hash")
    assert repos.users.by_email("ANA@example.com")["id"] == ana["id"]
    assert "password_hash" not in ana and repos.users.credentials("ana@example.com")["password_hash"] == "hash"
    assert repos.users.count() == 2 and repos.users.admins() == 1

    mine = repos.workspaces.create("Ana's workspace", ana["id"], personal=True)
    team = repos.workspaces.create("Team", ana["id"])
    repos.workspaces.set_member(team["id"], ben["id"], "viewer")
    repos.workspaces.set_member(team["id"], ben["id"], "editor")
    assert repos.workspaces.member_role(team["id"], ben["id"]) == "editor"
    assert [w["id"] for w in repos.workspaces.for_user(ana["id"])] == [mine["id"], team["id"]]
    assert repos.workspaces.personal(ana["id"])["id"] == mine["id"]
    assert repos.workspaces.roles(ben["id"]) == {team["id"]: "editor"}
    assert [m["user_id"] for m in repos.workspaces.members(team["id"])] == [ana["id"], ben["id"]]
    assert repos.workspaces.owners(team["id"]) == 1
    assert repos.workspaces.remove_member(team["id"], ben["id"]) == 1
    assert repos.workspaces.roles(ben["id"]) == {}


def test_login_counters_and_sessions():
    repos = Repos(Database("sqlite:///:memory:"))
    ana = repos.users.create("Ana", "user", "ana@example.com", "hash")
    assert repos.users.login_failed(ana["id"], None) == 1
    assert repos.users.login_failed(ana["id"], "2999-01-01") == 2
    assert repos.users.credentials("ana@example.com")["locked_until"] == "2999-01-01"
    repos.users.login_succeeded(ana["id"])
    row = repos.users.credentials("ana@example.com")
    assert row["failed_logins"] == 0 and row["locked_until"] is None and row["last_login_at"]

    session = repos.sessions.create(ana["id"], "hrs_secret", "2999-01-01T00:00:00+00:00", "test")
    assert "token_hash" not in session
    assert repos.sessions.by_token("hrs_secret")["id"] == session["id"]
    assert repos.sessions.by_token("hrs_other") is None
    assert repos.sessions.revoke_for_user(ana["id"]) == 1
    assert repos.sessions.by_token("hrs_secret")["revoked_at"]
    assert repos.sessions.purge("9999") == 1


def test_audit_log_filters():
    repos = Repos(Database("sqlite:///:memory:"))
    repos.audit.log("auth.login", "denied", actor_id=None, details={"email": "x@example.com"})
    repos.audit.log("auth.login", "ok", actor_id="usr_1")
    repos.audit.log("kb.delete", "ok", actor_id="usr_1", target_type="kb", target_id="kb_1")
    assert repos.audit.list()["total"] == 3
    assert repos.audit.list(action="auth")["total"] == 2
    assert repos.audit.list(outcome="denied")["items"][0]["details"] == {"email": "x@example.com"}
    assert [e["action"] for e in repos.audit.list(actor_id="usr_1")["items"]] == ["kb.delete", "auth.login"]
    assert repos.audit.purge("9999") == 3
