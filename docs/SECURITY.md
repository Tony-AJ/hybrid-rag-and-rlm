# Security and privacy

This document covers who can reach what, how people sign in, what is recorded, what is kept and for how long, and how data is deleted, backed up and restored. The API details are in [API.md](API.md#access), and the design decision is [ADR-0006](adr/0006-users-workspaces-migrations.md).

To report a vulnerability, open a private security advisory on the repository. Do not file a public issue.

## Isolation statement

No user can reach another user's documents, graph, retrieval results or conversations, unless they share a workspace.

| Thing | Who can reach it |
|---|---|
| A knowledge base, with its documents, passages, files, vectors, graph and lookups | Members of its workspace, as their role allows: viewer reads and asks, editor changes, owner deletes and manages members. |
| Retrieval results and answers | Only from the knowledge base named in the request, and only if the caller can read it. Retrieval and answers never search `document_ids` outside that knowledge base. |
| Conversations, messages, ratings and reports | The person who asked, while they can still read the knowledge base. Other members of the workspace cannot see them. |
| Users, keys, the audit log, the review queue, traces, model usage, the Phase 1 research routes | Admins (the instance role). |

How this is enforced:

- **One gate for ids.** Every route that names a knowledge base, document, job, conversation or message resolves it through `app/access.py`, using the caller's workspace roles. These are read from the database on every request, so a removal takes effect on the next request.
- **Missing and forbidden look the same.** Outside the workspace, every id answers 404, as for an id that does not exist. Lists leave such items out. Knowledge base names are unique per workspace, so a name says nothing about other workspaces.
- **Admins are operators.** They reach everything. Keep the admin role to the people who run the server.
- **Tested from outside.** `tests/test_isolation.py` runs every such route, through `/v1` and through the deprecated unversioned aliases, as:
  - an outsider, who must get 404 and leave nothing changed;
  - a viewer, who gets 403 on every change;
  - an editor;
  - a member who has just been removed.

## Accounts and credentials

| Credential | Form | Stored as | Ends |
|---|---|---|---|
| Password | 10–256 characters. Not only a few different characters, and not containing the user's name or email. | scrypt (N=2^14, r=8, p=1, 16-byte salt) | changed by the user, or reset by an admin |
| Session token | `hrs_` + 32 random bytes, shown once at sign-in | SHA-256 | `SESSION_TTL_HOURS` (default 7 days), sign-out, password change, or the account being disabled |
| API key | `hrr_` + 32 random bytes, shown once | SHA-256 | revoked, or the account being disabled |
| Bootstrap admin key | `ADMIN_API_KEY`, 16+ characters, from the environment | not stored | changing it and restarting |

Sign-in defences:

- **Same refusal for wrong password and unknown email.** Both give the same 401 and cost one scrypt each, so sign-in does not reveal which addresses have accounts.
- **Lockout.** After `LOGIN_MAX_FAILURES` (5) wrong passwords in a row, the account is locked for `LOGIN_LOCKOUT_MIN` (15) minutes. During the lock even the right password is refused, with 429 and `Retry-After`. An admin password reset lifts the lock.
- **Per-address limit.** Sign-in, sign-up and password-change attempts are limited to `RATE_LIMIT_LOGIN_PER_MIN` (10) per client address per minute.
- **Admin-created accounts by default.** Sign-up is closed (`ALLOW_SIGNUP=false`), so there is no race to become the first admin. The bootstrap admin creates the first accounts.
- **Disabling ends everything.** Disabling a user ends their sessions and revokes their keys at once. The last admin cannot be demoted, disabled or erased.

The web app keeps the session token in the browser's `localStorage`. Anyone who can run script on the page can read it. The app renders no HTML from documents or answers, and the nginx image serves only the built files. Use HTTPS in front of it.

## Prompt injection

Documents are untrusted. Someone who can upload to a workspace can write text that tries to steer the model. The defence does not depend on the model refusing (see `app/reasoning/untrusted.py`):

1. **Scope is fixed in code.** The model's only tool is a search query. The retriever is built for one knowledge base and one document scope, after authorisation. The model cannot name another knowledge base, document or user.
2. **Every sentence is checked.** An answer sentence is shown as stated only when a cited passage states it. Injected claims the documents do not state are marked uncertain or removed.
3. **Evidence cannot pose as the prompt.** Each passage goes into the prompt on one line. Line breaks, `ANSWER:` and `SEARCH:`, template headings, role labels such as `System:`, chat-template tokens and forged evidence entries are defused.
4. **Prompts stay on the server.** Responses never include prompts. An answer sentence that recites the prompt's instructions is removed, and if nothing else remains, the answer becomes an abstention. Traces with prompts are admin-only and exist only with `ENABLE_DEBUG_ROUTES`, which is off in prod.

What this does not stop: a document in your own workspace can still make the model say something the document itself states. That text is a cited fact from that document. Treat a knowledge base as only as trustworthy as the people who can upload to it. `tests/test_security.py` checks the points above with a model that obeys an injected document.

## What is recorded

**Audit log** (`GET /v1/admin/audit`). It records:

- sign-ins and their refusals and locks;
- sign-ups and sign-outs;
- password changes;
- creating, changing, disabling and erasing users;
- creating and revoking keys;
- workspace and membership changes;
- creating, changing and deleting knowledge bases;
- uploading and deleting documents;
- feedback reviews and retention purges;
- every 401 and 403 on the API.

Each event has the actor id, target, workspace, outcome, client address and request id. It never holds passwords, tokens, questions, answers or document text. An audit failure is logged and never fails the request.

**Application logs** hold:

- method, path (without the query string), status and time;
- ids, counts, sizes and timings;
- the names of answer steps.

With `LOG_CONTENT=false` (the default), they never hold questions, search queries, document text, answers or model output. Where such a field exists, the log says only how long it was (`<120 chars>`). `LOG_CONTENT=true` adds the first 300 characters, for debugging on a private server. The backend image runs uvicorn with `--no-access-log`, so query strings are not logged twice.

**Traces** (developer-only) hold the prompts, steps and check decisions of each answer. `TRACE_STORE=false` turns them off. `TRACE_MAX_ROWS` caps them, and retention ages them out.

## Retention and deletion policy

| Data | Kept until |
|---|---|
| Documents, files, passages, vectors, graph | The document, knowledge base or (with `delete_data`) its owner is deleted. Deletion removes all of them together, including the uploaded file. |
| Conversations, messages, ratings and reports | The person deletes the conversation, the knowledge base is deleted, the person is erased, or the conversation has been unused for `RETENTION_DAYS` (0, the default, keeps them). |
| Answer traces | `RETENTION_DAYS`, and at most `TRACE_MAX_ROWS` rows |
| Sessions | 30 days after they end |
| Audit events | `AUDIT_RETENTION_DAYS` (default 365; 0 keeps them) |
| Backups | Your backup folder. Retention does not reach them, so delete old backups yourself. |

The purge runs at server start, on `POST /v1/admin/retention/purge` (`GET /v1/admin/retention` previews it), and with `python scripts/purge.py [--dry-run]`.

**Erasing a person** (`DELETE /v1/admin/users/{id}?delete_data=true`) removes:

- their account, sessions, keys and memberships;
- their conversations, messages, ratings and reports;
- their personal workspace with its knowledge bases, documents, uploaded files, vectors and graph.

Knowledge bases in shared workspaces stay, because they belong to the workspace. Erasure is refused while the person is the only owner of a shared workspace, and while their personal workspace holds knowledge bases and `delete_data` is not set. Audit events keep the bare user id until they age out.

## Backup and restore

```bash
python scripts/backup.py create --out backups --label before-upgrade
python scripts/backup.py verify  backups/backup-20261205T120000Z-before-upgrade
python scripts/backup.py restore backups/backup-20261205T120000Z-before-upgrade --force   # server stopped
```

A backup holds the metadata database, the per-knowledge-base vector store and the uploaded files, with a SHA-256 manifest:

- **Database.** Copied with SQLite's online backup API, so the copy is consistent while the server runs.
- **Vector store and uploads.** Copied file by file. Take the backup while no document is being processed.

Restore checks the manifest first and refuses a damaged backup. It refuses to overwrite data without `--force`. It rewrites the stored upload paths when the folder has moved. A backup from an older schema is migrated when the server next opens it. Downgrades are not supported, so back up before upgrading.

**Backups contain everything, including password hashes and audit events. Store them encrypted, with the same access control as the server.**

## Deployment checklist

- `APP_ENV=prod`. This forces `AUTH_ENABLED=true`, turns debug and research routes off, and refuses wildcard CORS.
- A long random `ADMIN_API_KEY`. Create named admin accounts, then keep the bootstrap key offline.
- HTTPS in front of the app and the API (`deploy/compose.https.yml`, see [DEPLOYMENT.md](DEPLOYMENT.md#4-https)).
- `ALLOW_SIGNUP=false` unless the server is meant to be public.
- A backup schedule (`BACKUP_INTERVAL_HOURS`, on by default in the image), with copies kept off the host and stored encrypted.
- `RETENTION_DAYS` set to your policy.

## Known limits

- No single sign-on (OAuth, OIDC or SAML), no email verification, no multi-factor authentication, and no self-service password reset. An admin resets passwords.
- Rate limits and lockout counters for addresses are per process and in memory. Lockout counters for accounts are in the database. This is enough for the single API process the deployment runs (Stage 16). Several processes would need a shared limiter.
- One instance with SQLite. Postgres and several API processes need the job queue out of process (ADR-0002, ADR-0004, ADR-0006). Not done in Stage 16.
- The personal PDFs committed early in this repository's history are still in the history. Removing them needs a history rewrite, which is pending the owner's decision.
