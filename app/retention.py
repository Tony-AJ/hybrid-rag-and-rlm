"""What is kept, for how long, and how a person's data is erased (Stage 13 privacy).

Retention (`RETENTION_DAYS`, 0 keeps everything):

- conversations not used for that many days, with their messages and the
  feedback on them;
- answer traces (prompts, steps, check decisions) older than that.

Other cleanup:

- ended sessions (expired or signed out) are removed after 30 days, so the table
  does not grow;
- audit events are kept for `AUDIT_RETENTION_DAYS` (default 365, 0 keeps them).

Documents, passages and the graph stay until their owner deletes them. They are
the knowledge base, not a by-product.

The purge runs at server start, through `POST /v1/admin/retention/purge` (with a
dry run), and through `python scripts/purge.py`.

Erasure: `erase_user` removes an account and what belongs to it:

- sessions, keys and memberships;
- conversations, messages, ratings and reports;
- their personal workspace with its knowledge bases, documents, files, vectors
  and graph, when `delete_data` is set (otherwise a personal workspace that still
  holds knowledge bases blocks the erasure).

Knowledge bases in shared workspaces stay, because they belong to the workspace.
Audit events keep the bare user id (a random id that says nothing once the
account is gone) until they age out, so the record of what happened survives.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, Optional

from app.accounts import stamp, utcnow

SESSION_GRACE_DAYS = 30


class EraseRefused(Exception):
    pass


def cutoffs(retention_days: int, audit_retention_days: int, now=None) -> Dict[str, Optional[str]]:
    now = now or utcnow()
    return {
        "content": stamp(now - timedelta(days=retention_days)) if retention_days else None,
        "audit": stamp(now - timedelta(days=audit_retention_days)) if audit_retention_days else None,
        "sessions": stamp(now - timedelta(days=SESSION_GRACE_DAYS)),
    }


def purge(repos, retention_days: int, audit_retention_days: int, dry_run: bool = False, now=None) -> Dict[str, Any]:
    """Delete what is past its retention. With dry_run, only count it."""
    cut = cutoffs(retention_days, audit_retention_days, now)
    db = repos.db
    counts: Dict[str, int] = {}
    with db.transaction() as cur:
        if cut["content"]:
            old = "SELECT id FROM conversations WHERE updated_at < ?"
            counts["feedback"] = cur.execute(
                f"SELECT COUNT(*) FROM feedback WHERE conversation_id IN ({old})", (cut["content"],)
            ).fetchone()[0]
            counts["messages"] = cur.execute(
                f"SELECT COUNT(*) FROM messages WHERE conversation_id IN ({old})", (cut["content"],)
            ).fetchone()[0]
            counts["conversations"] = cur.execute(
                "SELECT COUNT(*) FROM conversations WHERE updated_at < ?", (cut["content"],)
            ).fetchone()[0]
            counts["traces"] = cur.execute(
                "SELECT COUNT(*) FROM traces WHERE created_at < ?", (cut["content"],)
            ).fetchone()[0]
            if not dry_run:
                cur.execute(f"DELETE FROM feedback WHERE conversation_id IN ({old})", (cut["content"],))
                cur.execute(f"DELETE FROM messages WHERE conversation_id IN ({old})", (cut["content"],))
                cur.execute("DELETE FROM conversations WHERE updated_at < ?", (cut["content"],))
                cur.execute("DELETE FROM traces WHERE created_at < ?", (cut["content"],))
        ended = "expires_at < ? OR (revoked_at IS NOT NULL AND revoked_at < ?)"
        counts["sessions"] = cur.execute(
            f"SELECT COUNT(*) FROM sessions WHERE {ended}", (cut["sessions"], cut["sessions"])
        ).fetchone()[0]
        if not dry_run:
            cur.execute(f"DELETE FROM sessions WHERE {ended}", (cut["sessions"], cut["sessions"]))
        if cut["audit"]:
            counts["audit_events"] = cur.execute(
                "SELECT COUNT(*) FROM audit_events WHERE at < ?", (cut["audit"],)
            ).fetchone()[0]
            if not dry_run:
                cur.execute("DELETE FROM audit_events WHERE at < ?", (cut["audit"],))
    return {"dry_run": dry_run, "cutoffs": cut, "removed" if not dry_run else "would_remove": counts}


def erase_user(svc, user_id: str, delete_data: bool = False) -> Dict[str, Any]:
    """Remove an account and what is theirs. Raises EraseRefused when their personal data would be orphaned."""
    repos = svc.repos
    user = repos.users.get(user_id)
    if user is None:
        raise LookupError(user_id)
    personal = repos.workspaces.personal(user_id)
    personal_kbs = repos.kbs.list(workspace_ids=[personal["id"]]) if personal else []
    if personal_kbs and not delete_data:
        raise EraseRefused(
            f"their personal workspace still has {len(personal_kbs)} knowledge base(s); "
            "pass delete_data to delete them too, or move them first"
        )
    owned = [
        w["id"]
        for w in repos.workspaces.for_user(user_id)
        if w["role"] == "owner" and w["id"] != (personal or {}).get("id") and repos.workspaces.owners(w["id"]) == 1
    ]
    if owned:
        raise EraseRefused(f"they are the only owner of workspace(s) {owned}; make someone else owner first")

    removed = {"knowledge_bases": 0, "documents": 0}
    for kb in personal_kbs:
        out = svc.delete_kb(kb["id"])
        removed["knowledge_bases"] += 1
        removed["documents"] += out["documents_removed"]
    with repos.db.transaction() as cur:
        convs = "SELECT id FROM conversations WHERE owner = ?"
        removed["feedback"] = cur.execute(
            f"DELETE FROM feedback WHERE owner = ? OR conversation_id IN ({convs})", (user_id, user_id)
        ).rowcount
        removed["messages"] = cur.execute(
            f"DELETE FROM messages WHERE conversation_id IN ({convs})", (user_id,)
        ).rowcount
        removed["conversations"] = cur.execute("DELETE FROM conversations WHERE owner = ?", (user_id,)).rowcount
        removed["sessions"] = cur.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,)).rowcount
        removed["api_keys"] = cur.execute("DELETE FROM api_keys WHERE user_id = ?", (user_id,)).rowcount
        removed["memberships"] = cur.execute("DELETE FROM workspace_members WHERE user_id = ?", (user_id,)).rowcount
        if personal:
            cur.execute("DELETE FROM workspace_members WHERE workspace_id = ?", (personal["id"],))
            cur.execute("DELETE FROM workspaces WHERE id = ?", (personal["id"],))
        cur.execute("UPDATE workspaces SET personal_of = NULL WHERE personal_of = ?", (user_id,))
        cur.execute("DELETE FROM users WHERE id = ?", (user_id,))
    return {"user_id": user_id, **removed}
