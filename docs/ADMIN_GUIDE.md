# Admin guide

For the person who runs a Gloss server: people and access, workspaces, the answer settings
that matter, the review queue, privacy, and routine care. Installing the server is covered in
[DEPLOYMENT.md](DEPLOYMENT.md), and incidents in [OPERATIONS.md](OPERATIONS.md).

## 1. First sign-in

The server starts with one bootstrap key, `ADMIN_API_KEY` from `.env`. Open Gloss, choose
**Use an access key**, and paste it. Then:

1. **People → Add a person** for yourself, with the role *admin*. The first password is shown once.
2. Sign out, and sign in as that person.
3. Keep the bootstrap key offline, for emergencies. Everything you do as a named admin is
   attributed to you in the audit log.

## 2. People and access

| Task | Where |
|---|---|
| Add a person | **People → Add**: email, name, role (*user* or *admin*). Without a password, a random one is shown once. |
| Reset a password | **People → Set a new password**: ends their sessions and lifts a lock |
| Disable someone | **People → Disable**: ends their sessions and revokes their keys at once |
| Erase someone | **People → Erase**: removes the account, sessions, keys, memberships, conversations and ratings; optionally their personal knowledge bases |
| Keys for scripts and services | **Access keys → Create**: shown once. Prefer people creating their own keys under **Account**: a key acts as its owner, never with more rights. |
| Let people sign up themselves | `ALLOW_SIGNUP=true` (off by default) |

After 5 failed sign-ins in a row (`LOGIN_MAX_FAILURES`) an account is locked for 15 minutes
(`LOGIN_LOCKOUT_MIN`). A new password lifts the lock. The last admin can't be demoted, disabled
or erased.

## 3. Workspaces

Every knowledge base belongs to a workspace. Everyone has a personal workspace. For a team,
create a shared workspace under **Workspaces** and add members as *viewer* (read and ask),
*editor* (also upload and change) or *owner* (also delete and manage members). Someone outside
a workspace gets "not found" for its knowledge bases, the same as for a knowledge base that
doesn't exist. Admins reach every workspace.

Conversations are private to the person who asked, even in a shared workspace.

## 4. Answer settings that matter

Set these in `.env` and restart the API. The defaults are the measured configuration.

| Setting | Default | When to change |
|---|---|---|
| `LLM_PROVIDER`, `LLM_MODEL` | `groq`, `openai/gpt-oss-120b` in production | `gpt-oss-20b` costs about half and answered 24/40 instead of 27/40, with 2 unsafe answers instead of 1 ([PERFORMANCE.md](PERFORMANCE.md#models-and-cost)) |
| `LLM_FALLBACK_PROVIDER`, `LLM_FALLBACK_KEY_ENV` | none | a second account or provider to use during outages and rate limits |
| `VERIFIER_ENABLED` | true | keep it on: the checks are what stop unsupported answers |
| `RELATION_VERIFY` | true | **Open decision.** On the product evaluation it blocked 7 correct answers whose facts sat in tables or short "X is Y" sentences. Off: 31/40 correct but 2 unsafe; on: 27/40 and 1 unsafe ([EVALUATION.md](EVALUATION.md)). Keep it on where a wrong answer costs more than a missing one. |
| `RLM_MAX_STEPS`, `RLM_MAX_RETRIEVALS` | 3, 3 | more steps help multi-step questions, at more tokens and time |
| `QUESTION_MAX_INPUT_TOKENS`, `QUESTION_MAX_OUTPUT_TOKENS` | 24000, 4000 | the most one question may spend |
| `LLM_PRICE_INPUT_PER_MTOK`, `LLM_PRICE_OUTPUT_PER_MTOK` | unset | set to your provider's prices to show `cost_usd` on each answer |
| `RATE_LIMIT_PER_MIN`, `RATE_LIMIT_MODEL_PER_MIN` | 600, 30 | per person; questions count against the second |

Each knowledge base also has **Answer settings** (on its Documents page) for its own defaults.

## 5. Review queue

**Review queue** lists the claims people reported as unsupported, with the answer, the marked
claim and the cited sources. For each one, decide:

- **Reviewed.** The report was right. Fix the cause: a missing or outdated document, or a fact
  written in a way retrieval misses (see the tips in the [user guide](USER_GUIDE.md#5-when-an-answer-is-wrong)).
- **Dismissed.** The answer was supported. Add a note saying why.

Ratings (thumbs) are listed too. A cluster of bad ratings on one knowledge base usually means
a missing or outdated document.

## 6. Audit, privacy and retention

- **Audit log** keeps sign-ins and failures, account, key and workspace changes, creations and
  deletions, backups, and every refused request. It records ids and outcomes, never passwords,
  tokens, questions or document text.
- Logs leave out questions and document text unless `LOG_CONTENT=true`. Leave it off in
  production.
- `RETENTION_DAYS` (default: keep) removes old conversations and traces, and
  `AUDIT_RETENTION_DAYS` (365) old audit events. **Audit log → What is kept** shows what a purge
  would remove, and runs it.
- Erasing a person (section 2) is the deletion path for a data-subject request.

## 7. Routine care

| How often | What |
|---|---|
| Continuous | `scripts/monitor.py` from cron with a webhook ([DEPLOYMENT.md](DEPLOYMENT.md#7-monitoring-and-alerting)) |
| Daily (automatic) | a backup into `/backups`, the newest 14 kept |
| Weekly | copy backups off the host; look at the review queue and the failed documents |
| Monthly | check disk growth in `/v1/admin/metrics`; rotate the provider key if your policy says so; read the audit log for refused requests |
| Before an upgrade | `POST /v1/admin/backups` with a label, then follow the release steps in [DEPLOYMENT.md](DEPLOYMENT.md#9-releases-and-rollback) |
| Twice a year | restore a backup on a spare machine to prove it works ([OPERATIONS.md](OPERATIONS.md#restore-from-a-backup)) |
