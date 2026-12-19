# Product API (v1)

This is the HTTP API for knowledge bases, documents, retrieval, answers, conversations and feedback. It is served under `/v1`. The machine-readable contract is `GET /openapi.json`, and interactive docs are at `/docs` (Swagger UI) and `/redoc`.

Related documents: [INGESTION.md](INGESTION.md) (uploads and processing), [RETRIEVAL.md](RETRIEVAL.md) (evidence ranking), [REASONING.md](REASONING.md) (the loop, checks and citations).

## Conventions

| Topic | Rule |
|---|---|
| Versioning | Every product route is under `/v1`. The old unversioned paths (`/answers`, `/documents`, …) still work but are deprecated: they return `Deprecation: true` and a `Link` header pointing to the `/v1` path, and they are not in OpenAPI. Within v1, fields may be added but declared fields are not removed or retyped. |
| Auth | `Authorization: Bearer <token>` or `X-API-Key: <token>`, where the token is a session token from sign-in or an API key (see [Access](#access)). `GET /health`, `GET /ready`, `POST /v1/auth/login` and `POST /v1/auth/register` are open. |
| Errors | Always `{"error": {"code", "message", "request_id", "details"}}`, with the HTTP status. `request_id` matches the `X-Request-ID` response header and the server logs. |
| Pagination | List endpoints take `limit` and `offset` and return `total`, `limit`, `offset`. |
| Ordering | Newest first for history, conversations, traces and feedback. Creation order for knowledge bases, documents and messages. Rows written in the same millisecond keep insertion order. |
| Time | ISO 8601 UTC strings. |
| Request ids | Send `X-Request-ID` to set the id (up to 64 letters, digits, `.`, `-` and `_`); otherwise the server generates one. |

Statuses used across the API:

| Status | Meaning |
|---|---|
| 400 | a value is invalid in context (for example a blank name) |
| 401 | the session or API key is missing, invalid, expired or revoked, or the account is disabled |
| 403 | the caller's role (instance or workspace) does not allow the action |
| 404 | not found, or in a workspace the caller is not a member of |
| 409 | conflicts with the current state (duplicate name, document still processing, conversation from another KB, open report) |
| 413 / 415 | upload too large / unsupported type; for answers, 413 means the prompt exceeds the model context |
| 422 | request validation failed (`details` lists the fields) |
| 429 | rate limit (`Retry-After`, `X-RateLimit-Limit`) or model quota |
| 502 / 503 / 504 | the model's reply was unusable / the model is unavailable / the model timed out |

## Access

| Setting | Effect |
|---|---|
| `AUTH_ENABLED` | Off by default in dev and test, where every caller is the local `anonymous` admin. Prod refuses to start without it. |
| `ADMIN_API_KEY` | Bootstrap admin key (16+ characters, from the environment or `.env`). It is never stored, and is read once at startup. |
| `RATE_LIMIT_PER_MIN` | Limit for all product requests, per caller per minute (default 600; 0 turns it off). |
| `RATE_LIMIT_MODEL_PER_MIN` | Limit for requests that call the model (`/answers`, `/kb/{id}/ask`), per caller per minute (default 30). |
| `ALLOW_SIGNUP` | `true` lets anyone create an account with `POST /v1/auth/register`. Default `false`: an admin creates accounts. |
| `SESSION_TTL_HOURS` | How long a sign-in session lasts (default 168, at most 2160). |
| `LOGIN_MAX_FAILURES`, `LOGIN_LOCKOUT_MIN` | Wrong passwords in a row before an account is locked (default 5), and for how long (default 15 min). |
| `RATE_LIMIT_LOGIN_PER_MIN` | Sign-in, sign-up and password-change attempts per client address per minute (default 10). |

### Accounts and sign-in

People sign in with an email address and a password and get a session token (`hrs_…`), shown once. Scripts use API keys (`hrr_…`). Every key belongs to a user and never has a higher role than that user. Only the SHA-256 of a token or key is stored. Passwords are hashed with scrypt and must be 10 to 256 characters long, with more than a few different characters, and must not contain the user's name or email address.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/v1/auth/options` | – | `{"auth_enabled", "signup", "password_min", "password_max"}`; open, for the sign-in page |
| POST | `/v1/auth/login` | `{"email", "password"}` | `{"token", "expires_at", "user"}`. A wrong password and an unknown email give the same 401. A locked account gives 429 with `Retry-After`. A disabled account gives 403. |
| POST | `/v1/auth/register` | `{"email", "name", "password"}` | 201, signed in, with a personal workspace. 403 unless `ALLOW_SIGNUP=true`. 409 if the email is taken. |
| POST | `/v1/auth/logout` | – | ends the current session (400 for an API key: revoke it instead) |
| POST | `/v1/auth/password` | `{"current_password", "new_password"}` | Ends every session of the user. For a session caller, the response carries a new `token` for this device. |
| GET / POST | `/v1/auth/api-keys` | `{"name"}` | the caller's own keys / a new one, shown once |
| DELETE | `/v1/auth/api-keys/{id}` | – | revokes one of the caller's keys (404 for anyone else's) |
| GET | `/v1/me` | – | the caller (`id`, `name`, `role`, `kind`, `user`), their `workspaces` with their role in each, `default_workspace`, and what the server offers (`server`) |

Roles:

- **user**: the knowledge bases of their workspaces, as their workspace role allows, and their own conversations, history, feedback and keys.
- **admin**: everything, in every workspace, plus users, all API keys, the audit log, the feedback review queue, traces, model usage and retrieval debug.

### Workspaces

Every knowledge base belongs to a workspace. Knowledge base names are unique within a workspace. A new account gets a personal workspace. Data from before Stage 13 is in the **Shared** workspace.

| Workspace role | Can |
|---|---|
| viewer | read documents, passages, the map and search, and ask questions |
| editor | viewer, plus upload, retry, read again, remove documents, create knowledge bases and edit their settings |
| owner | editor, plus delete knowledge bases, rename the workspace and manage its members |

Isolation. Every route that names a knowledge base, document, job, conversation or message checks the caller's role in the workspace it belongs to (`app/access.py`). A caller with no role there gets 404, exactly as for an id that does not exist. Lists (`/v1/knowledge-bases`, `/v1/documents`, `/v1/conversations`, `/v1/history`) leave out what the caller cannot read. Retrieval and answers never search `document_ids` outside the requested knowledge base. Conversations and feedback stay personal even inside a shared workspace. Someone removed from a workspace loses access at once, including to their own conversations there. The Phase 1 research routes (`/nodes`, `/edges`, `/search`, `/pdf`, `/graph`, `/stats`, `/rlm`) sit outside any workspace and are admin only.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/v1/workspaces` | – | the caller's workspaces with `role`, `members` and `knowledge_bases` (an admin sees every workspace) |
| POST | `/v1/workspaces` | `{"name"}` | 201; the caller is its owner |
| GET | `/v1/workspaces/{id}` | – | the workspace with `member_list` (members only; anyone else gets 404) |
| PATCH | `/v1/workspaces/{id}` | `{"name"}` | renamed (owner) |
| DELETE | `/v1/workspaces/{id}` | – | deleted (owner). 409 while it has knowledge bases, and always for Shared and personal workspaces. |
| PUT | `/v1/workspaces/{id}/members` | `{"email" or "user_id", "role"}` | adds a member or changes their role (owner). A workspace always keeps one owner (409). |
| DELETE | `/v1/workspaces/{id}/members/{user_id}` | – | removes a member (owner), or lets a member leave |

### Users and keys (admin)

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/v1/admin/users` | – | every user (never a password hash) |
| POST | `/v1/admin/users` | `{"email", "name", "role", "password"?}` | 201, with a personal workspace. Without `password`, a random one is returned once in `password`. |
| PATCH | `/v1/admin/users/{id}` | `{"name"?, "role"?, "disabled"?, "password"?}` | Disabling ends the user's sessions and revokes their keys. A new password ends their sessions and lifts a lock. The last admin cannot be demoted or disabled (409). |
| POST | `/v1/admin/api-keys` | `{"name", "role": "user"\|"admin", "user_id"?}` | 201, the key record plus `key`, shown only once. Without `user_id`, a service user with the key's name is created as an editor of Shared. |
| GET | `/v1/admin/audit` | `action` (or a prefix such as `auth`), `actor_id`, `outcome` (`ok`, `denied`, `locked`), `since` | Security events, newest first: sign-ins and refusals, sign-ups, sign-outs, password changes, user, key, workspace and member changes, knowledge base and document creation and deletion, feedback reviews, and every 401 or 403 on the API. Each event has the actor, target, workspace, client address and request id. Passwords, tokens, questions and document text are never recorded. |
| DELETE | `/v1/admin/users/{id}?delete_data=` | – | Erases the account, sessions, keys, memberships, conversations and feedback, and with `delete_data=true` the personal workspace's knowledge bases. 409 for the last admin, yourself, a sole owner of a shared workspace, or a personal workspace with knowledge bases when `delete_data` is not set. |
| GET | `/v1/admin/retention` | – | `RETENTION_DAYS`, `AUDIT_RETENTION_DAYS`, `LOG_CONTENT`, and what a purge would remove |
| POST | `/v1/admin/retention/purge` | `{"dry_run"?}` | removes conversations, traces, ended sessions and audit events past retention ([SECURITY.md](SECURITY.md#retention-and-deletion-policy)) |
| GET | `/v1/admin/api-keys` | – | key records (never the key or its hash) |
| DELETE | `/v1/admin/api-keys/{id}` | – | the revoked record; the key is refused from the next request on |
| GET | `/v1/admin/metrics?format=json\|prometheus` | – | operational metrics: requests by route group and status, p50/p95 and 5xx over five minutes, model calls, tokens and errors, ingestion jobs, storage bytes, free disk, process memory, backup age ([DEPLOYMENT.md](DEPLOYMENT.md#7-monitoring-and-alerting)) |
| POST | `/v1/admin/backups` | `{"label"?}` | 201: a consistent backup while the server runs (waits for the document being processed), then prunes beyond `BACKUP_KEEP` |
| GET | `/v1/admin/backups` | – | backups newest first, with schema version and counts, plus `keep` and `interval_hours` |

```bash
export ADMIN_API_KEY=…   # in the server environment
curl -X POST localhost:8000/v1/admin/api-keys -H "Authorization: Bearer $ADMIN_API_KEY" \
     -H 'Content-Type: application/json' -d '{"name": "analyst"}'
# {"id": "key_…", "role": "user", "prefix": "hrr_…", "key": "hrr_…", …}
```

## Knowledge bases

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/knowledge-bases` | `{"name", "description", "settings", "workspace_id"?}`. 201. Without `workspace_id`, it goes in the caller's default workspace. Needs editor. 409 if the name is taken in that workspace. |
| GET | `/v1/knowledge-bases` | the knowledge bases the caller can read, paged, with per-KB stats; `workspace_id` filter |
| GET | `/v1/knowledge-bases/{id}` | with stats (documents, chunks, entities, relations, vectors) |
| PATCH | `/v1/knowledge-bases/{id}` | any of `name`, `description`, `settings`. `settings` replaces the stored settings. Needs editor. |
| DELETE | `/v1/knowledge-bases/{id}` | Removes the KB with its documents, files, vectors, graph, traces, conversations, messages and feedback. Returns counts. 409 while a document is processing. Needs owner. |
| GET | `/v1/knowledge-bases/{id}/documents` | paged; `status` filter |
| GET | `/v1/knowledge-bases/{id}/graph` | entities and relations (`limit`, `verified_only`) |
| GET | `/v1/knowledge-bases/{id}/lookup?identifier=` | chunks that state an exact identifier |

`settings` holds the answer defaults for the KB. A value sent in the request wins over the KB's setting, which wins over the server setting:

| Key | Range | Server default |
|---|---|---|
| `top_k` | 1–20 | 5 |
| `min_confidence` | 0–1 | 0.5 |
| `verified_only` | bool | false |
| `max_steps`, `max_retrievals` | 1–10 | `RLM_MAX_STEPS`, `RLM_MAX_RETRIEVALS` |
| `verify`, `relation_verify` | bool | `VERIFIER_ENABLED`, `RELATION_VERIFY` |

Unknown keys are rejected (422).

## Documents and ingestion jobs

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/documents` | multipart `file` and `kb_id` (omitted: the `default` KB, created on first upload). Returns 202 with the document and job. Re-uploading the same content returns 200 with `duplicate: true`. A new version: add `replaces=<document id>`; the new document gets `version` n+1 and `replaces`, the old version keeps answering until the new one completes and is then removed (a failed new version leaves the old one in place). Errors: 413 (size), 415 (type), 409 (embedding model mismatch, `replaces` in another knowledge base, or a newer version already being ingested). |
| GET | `/v1/documents` | paged; `kb_id` and `status` filters; `stale` lists the pipeline versions that changed since ingestion |
| GET | `/v1/documents/{id}` | with its jobs |
| GET | `/v1/documents/{id}/chunks` | chunks with page, section, offsets and relations |
| GET | `/v1/documents/{id}/history` | processing events |
| POST | `/v1/documents/{id}/retry` | failed documents only (409 otherwise) |
| POST | `/v1/documents/{id}/reingest` | when stale, or with `force=true` |
| DELETE | `/v1/documents/{id}` | removes its chunks, vectors and only the graph edges whose evidence is gone |
| GET | `/v1/jobs/{id}` | `pending` → `processing` → `completed` / `failed` |

Supported types are PDF, DOCX, Markdown and plain text. See [INGESTION.md](INGESTION.md).

## Retrieval

`POST /v1/retrieval/search` takes `{"query", "kb_id", "mode": "hybrid"|"vector"|"graph", "top_k", "document_ids", "verified_only", "min_confidence", …}`. It returns ranked evidence with scores, origin, hop and source (document, page, section), plus warnings and timings. No model is called. `GET /v1/retrieval/config` returns the frozen fusion settings. `POST /v1/retrieval/debug` is for admins and requires debug routes. Details are in [RETRIEVAL.md](RETRIEVAL.md).

## Questions

### In a conversation: `POST /v1/kb/{kb_id}/ask`

```json
{"question": "What is the rating of the TX-440 inverter?",
 "conversation_id": null,          // omitted or null: a new conversation
 "stream": false,
 "document_ids": null, "top_k": null, "verify": null, "relation_verify": null,
 "min_confidence": null, "verified_only": null, "max_steps": null, "max_retrievals": null}
```

The response is the [answer](#the-answer) plus:

- `conversation_id`, `message_id`;
- `question`, the text as asked;
- `effective_question`, the text actually answered;
- `context_from`, the id of the earlier message whose question was attached, or null.

**Follow-up context.** When a question names nothing the knowledge base knows (for example "And its rating?"), the latest earlier question in the conversation that does name something is attached to it. Only the user's earlier questions are used, never earlier answers. An answer is model output, and reusing it would let an unchecked claim into the next prompt as if the user had said it.

**Storage.** A conversation is created together with its first stored message. A failed answer (for example 429 or 504) therefore leaves no conversation behind.

**Streaming** (`"stream": true`) returns `text/event-stream`:

```
event: start
data: {"answer_id": "…", "request_id": "…"}

event: progress
data: {"event": "search", "t_ms": 12.4, "step": 1, "query": "TX-440 rating", "retrieved": 5, "new_evidence": 5}

event: progress
data: {"event": "generation", "t_ms": 640.2, "stage": "step"}

event: answer
data: { …the same JSON as the non-streamed response… }
```

If the model fails, the last event is `event: error` with `{"status", "code", "message"}`. Validation errors (404, 409, 422) are returned as normal HTTP errors before the stream starts. Progress events never contain prompts, evidence text or model output. A `: keepalive` comment is sent every 15 s.

### Without a conversation: `POST /v1/answers`

This takes the same options plus `question` and `kb_id`, and returns the [answer](#the-answer) without storing a message.

### The answer

| Field | Meaning |
|---|---|
| `answer` | the final text, after the checks |
| `status` | `answered`, `abstained`, `corrected`, `ambiguous` or `conflict` |
| `reason` | why it abstained or was changed (null when answered) |
| `facts` | sentences that the cited chunks state: `{"text", "citations": [ids]}` |
| `uncertain` | sentences no chunk states: `{"text", "citations", "why"}` |
| `citations` | `{"id", "chunk_id", "document_id", "filename", "title", "page", "section", "quote"}` |
| `documents`, `multi_document` | citations grouped by document |
| `checks` | every check decision (gate, relver, ambiguity, conflict) |
| `loop` | stop reason, steps, and `draft` (the model's text when a check changed it) |
| `usage`, `model`, `limits` | tokens, calls, latency; model; the limits applied |
| `warnings` | for example, documents outside the scope, or no sentence supported |
| `answer_id` | also the trace id (`GET /v1/traces/{id}`, admin) |

## Conversations, history and feedback

| Method | Path | Notes |
|---|---|---|
| GET | `/v1/conversations` | the caller's conversations (admins see all); `kb_id` filter; paged |
| GET | `/v1/conversations/{id}` | with its messages (paged); each message carries the caller's own `feedback` (rating, reports) |
| PATCH | `/v1/conversations/{id}` | `{"title"}` |
| DELETE | `/v1/conversations/{id}` | with its messages and their feedback |
| GET | `/v1/history` | the caller's messages across conversations, newest first; `kb_id` and `status` filters |
| GET | `/v1/messages/{id}` | one message, with its full response and the caller's feedback |
| POST | `/v1/messages/{id}/feedback` | `{"rating": "up"\|"down", "comment"}`; one rating per caller, a new one replaces it |
| POST | `/v1/messages/{id}/report` | `{"comment", "claim"}`: "this answer is not supported". 409 while the caller's previous report on it is open. |

Another user's conversations and messages return 404.

### Review (admin)

| Method | Path | Notes |
|---|---|---|
| GET | `/v1/admin/feedback` | `kind` (`rating`, `unsupported`), `status`, `kb_id`; each item carries the question, answer, citations, uncertain sentences and trace id; `summary` totals ratings and reports |
| PATCH | `/v1/admin/feedback/{id}` | `{"status": "reviewed"\|"dismissed"\|"open", "note"}`; reports only (409 for ratings) |

## Developer and admin diagnostics

These are only available when `ENABLE_DEBUG_ROUTES` is on (off in prod by default), and only to admins: `GET /v1/traces`, `GET /v1/traces/{id}`, `GET /v1/llm/health`, `GET /v1/llm/usage`, `POST /v1/retrieval/debug`.

## Health

`GET /health` (liveness) and `GET /ready` (readiness: stores, metadata DB schema version, worker, writable paths; 503 with the failing checks) are unauthenticated and unversioned.

## Limitations

- **Rate limits are per process, in memory.** With several instances, each one counts separately. A shared limiter comes with Stage 16 (deployment).
- **No single sign-on.** Accounts use an email and a password. There is no OAuth, OIDC or SAML, no email verification and no self-service password reset by email: an admin resets passwords.
- **Streaming covers progress and the final answer only.** The answer text is produced and then checked, so it is not streamed token by token.
