# Operations runbook (Stage 16)

What to watch, what each alert means, and the steps for the incidents we expect. Setup is in
[DEPLOYMENT.md](DEPLOYMENT.md). Commands assume the compose stack on the host, run from the
repository folder. `$URL` is the public URL, and `$KEY` is an admin key.

```bash
alias dc='docker compose'
api() { curl -fsS -H "Authorization: Bearer $KEY" "$URL/api$1"; }
```

## Daily look (two minutes)

```bash
python scripts/monitor.py --url "$URL"                       # status ok / warning / critical
api /v1/admin/metrics | python -m json.tool | less           # the numbers behind it
api /v1/admin/backups                                        # newest backup and its counts
```

Look at: answers p95 (`requests.groups.answers.window`), `model.totals.errors`, `ingestion.failed_24h`,
`storage.disk.free_gb`, and `backups.age_hours`.

## Alerts

| Alert | Likely cause | First step |
|---|---|---|
| API not ready | container down or restarting; a store not writable; model failed to load | [API down](#api-down-or-not-ready) |
| metrics unavailable | API down, or the monitor key was revoked | check `/api/health`; check the key |
| disk free / disk used | uploads, backups or logs filling the disk | [Disk full](#disk-filling-up) |
| server errors (5xx) | model provider outage (503), a bug (500), timeouts (504) | [Errors](#5xx-errors) |
| answer p95 slow | slow provider, rate limits, CPU saturated by ingestion | [Slow answers](#slow-answers) |
| ingestion failed / waiting | a malformed file; worker stopped; a large backlog | [Ingestion](#ingestion-failures-or-backlog) |
| model errors | provider outage, rate limit or quota, rejected key | [Model provider](#model-provider-failing) |
| memory | a very large upload in progress; a leak | `dc stats`; restart the backend if it keeps growing |
| no recent backup | scheduler failed (see logs); `BACKUP_INTERVAL_HOURS=0` | [Backups](#backups-failing) |

## API down or not ready

```bash
dc ps                                   # health of each container
curl -s "$URL/api/ready" | python -m json.tool    # which check fails
dc logs --tail 100 backend
```

- `service` failing: the embedding model or a store didn't load. Look for the exception in
  the logs. A damaged Chroma folder: restore the latest backup.
- `metadata_db` failing: the SQLite file is unreadable or locked. Check the disk and the
  `app-data` volume.
- `ingestion_worker` false: the worker thread died. Run `dc restart backend`. Interrupted jobs
  go back into the queue on start.
- `*_store` / `upload_dir` not writable: volume permissions. The backend runs as uid 10001.
- `database schema N is newer than this release` in the logs: older code was started on data
  a newer release migrated. Deploy the newer release again, or restore the pre-upgrade backup
  ([rollback](DEPLOYMENT.md#9-releases-and-rollback)).
- The container keeps restarting with `SettingsError`: a setting in `.env` is invalid. The
  message names it. `APP_ENV=prod` also refuses the mock model and requires an admin key.

## 5xx errors

Every error response carries a `request_id`. Find it with `dc logs backend | grep <id>`.

- **503** with a provider name: the model provider is failing. See below. Search and document
  pages keep working without the model.
- **504**: a request passed `REQUEST_TIMEOUT_S`, usually a slow model call.
- **500**: a bug. Keep the log lines around the request id and open an issue. Questions and
  document text are not in the logs unless `LOG_CONTENT=true`.

## Slow answers

- `model.providers[].latency_ms / calls` shows the provider's own time. If that's the slow
  part, the provider is slow or rate-limiting (`errors.rate_limited`).
- If CPU is saturated during uploads (`dc stats`), ingestion is competing with questions. The
  load test showed this ([PERFORMANCE.md](PERFORMANCE.md)). Upload large batches off-peak.
- One process serves about 11 answers/s with the model at 1.5 s per call. Past that, requests
  queue.

## Ingestion failures or backlog

```bash
api "/v1/documents?status=failed" | python -m json.tool     # the error per document
api "/v1/documents/<id>/history"                             # the job's steps and events
```

- A malformed, encrypted or scanned PDF fails with a parse error. The user re-uploads a fixed file.
- Fix the cause, then retry: `curl -X POST -H "Authorization: Bearer $KEY" $URL/api/v1/documents/<id>/retry`.
- A growing `oldest_pending_s` with an idle CPU means the worker has stopped:
  `dc restart backend`.

## Model provider failing

- `model.providers[].errors` by kind: `unavailable` (no key, key rejected, unknown model or
  unreachable server: check `GROQ_API_KEY` / `LLM_BASE_URL`, then run `dc up -d backend`),
  `rate_limited` / `quota_exhausted` (limits: wait, raise the limit, or set `LLM_FALLBACK_PROVIDER`),
  `timeout` / `transient` (outage or slowness: check the provider's status page),
  `context_too_long` (a prompt over the model's window: lower `RETRIEVAL_TOP_K`).
- With a fallback configured (`LLM_FALLBACK_PROVIDER`, `LLM_FALLBACK_KEY_ENV`), calls move to it
  on these errors automatically.
- While the model is down, answers return 503 and nothing half-done is stored. Search,
  documents and history keep working. The staging test checks this on every run.

## Disk filling up

```bash
api /v1/admin/metrics | python -c "import json,sys; s=json.load(sys.stdin)['storage']; print(s)"
docker system df
```

- Backups: lower `BACKUP_KEEP`, or copy old ones off the host and delete them from the volume.
- Docker images from old releases: `docker image prune` (keep the previous release for rollback).
- Retention: `RETENTION_DAYS` removes old conversations and traces.
  `api /v1/admin/retention` shows what a purge would remove.

## Backups failing

`dc logs backend | grep -i backup` shows "scheduled backup failed" with the reason, usually disk
space or permissions on `/backups`. Take one by hand to confirm the fix:

```bash
curl -X POST -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"label":"manual"}' "$URL/api/v1/admin/backups"
```

## Restore from a backup

Restoring replaces all data with the backup's. Anything written since that backup is lost.

```bash
api /v1/admin/backups                                  # pick the backup name
dc stop backend                                        # nothing may write during a restore
dc run --rm --no-deps backend python scripts/backup.py verify  /backups/<name>
dc run --rm --no-deps backend python scripts/backup.py restore /backups/<name> --force
dc start backend
python scripts/deploy_check.py --url "$URL"            # and look at a few known documents
```

The restore checks every file against the backup's manifest first, and refuses a damaged
backup. A backup from an older schema is migrated when the API starts. The staging test
(`scripts/stack_test.py`) runs this procedure on every CI run.

To restore on a new host, copy the backup folder into that host's `app-backups` volume and
run the same commands.

## Security incidents

- **A key leaked:** revoke it (`DELETE /api/v1/admin/api-keys/<id>`, or disable the user).
  For the bootstrap `ADMIN_API_KEY`, change it in `.env` and run `dc up -d backend`. Then read
  `api "/v1/admin/audit"` for what the key changed: creations, deletions and key or user
  changes are recorded with the key's user, and so is every request it was refused.
- **A provider key leaked:** rotate it at the provider first, then in `.env`.
- **Unexpected access:** the audit log keeps sign-ins, failures, key and user changes,
  deletions and every refused request, with client addresses and request ids. See
  [SECURITY.md](SECURITY.md).

## After an incident

Write down what happened, when it was noticed (alert or user), the impact (which requests,
which data), the cause, and the fix. Then say what will catch it earlier next time: a
threshold, a test, or a check in `scripts/stack_test.py`.
