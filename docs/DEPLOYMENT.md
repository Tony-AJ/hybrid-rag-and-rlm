# Deployment (Stage 16)

How to run Gloss and its API in production: containers, host sizing, HTTPS, secrets, logs,
monitoring, backups, releases and rollback. Day-to-day operation and incident steps are in
[OPERATIONS.md](OPERATIONS.md). Security settings are in [SECURITY.md](SECURITY.md).

## 1. What runs

```
            internet
               │ 443 (HTTPS, Let's Encrypt)
         ┌─────▼─────┐   deploy/compose.https.yml (optional)
         │   Caddy   │
         └─────┬─────┘
               │ 8080
         ┌─────▼──────────────┐  Dockerfile.frontend: unprivileged nginx
         │ frontend           │  serves the built app, security headers, /healthz,
         │ (Gloss + proxy)    │  proxies /api/* to the backend (prefix stripped)
         └─────┬──────────────┘
               │ 8000 (internal network only)
         ┌─────▼──────────────┐  Dockerfile.backend: uvicorn, one process
         │ backend (API)      │  ingestion worker, backup schedule, SQLite metadata,
         │                    │  Chroma per knowledge base; embedding model in the image
         └──┬──────────────┬──┘
     volume app-data   volume app-backups
       /data              /backups
```

- **One backend process.** The ingestion worker, the SQLite metadata store and the graph
  writer run in-process (ADR-0004), so don't scale the backend to several replicas. One process
  handled about 11 answers/s at 32 concurrent users in the load test ([PERFORMANCE.md](PERFORMANCE.md)).
- The API port is not published. Everything goes through the frontend's `/api/` proxy.
- The backend image holds the app code only: no research code and no user data. Every store
  is under `/data`. The embedding model is downloaded at build time, so the container starts
  without network access to Hugging Face.
- Both containers run as unprivileged users and restart on failure (`unless-stopped`).
  Health checks gate startup: the frontend starts only once `/ready` passes.

## 2. Host

| | Minimum | Recommended |
|---|---|---|
| CPU | 2 vCPU | 4 vCPU (embedding is CPU-bound: about 48 PDF pages/s on 12 threads) |
| Memory | 2 GB | 4 GB (the API uses about 450–600 MB; the container limit is 2 GB) |
| Disk | 10 GB | 20 GB + 3× your documents (data, plus backups) |
| GPU | not needed | not needed with a hosted model |
| OS | any Linux with Docker Engine 24+ and Compose v2 | |

- **Model.** A hosted model (Groq) needs no GPU, only outbound HTTPS. To run Ollama on the
  same host instead, add the model's memory: about 16 GB RAM, or a GPU with enough VRAM, for a
  20B model. Then set `LLM_PROVIDER=ollama` and `LLM_BASE_URL`.
- **Storage growth.** Each document keeps its original file, its chunks and graph in SQLite,
  and a 384-number vector per chunk in Chroma. Backups are full copies, so with `BACKUP_KEEP=14`
  they need up to 14× the data. `GET /v1/admin/metrics` reports the bytes under each store and
  the free disk: watch it for the first weeks and size the disk from that growth.
- Measured sizes: backend image 592 MB, frontend 76 MB.

## 3. First deploy

```bash
git clone https://github.com/Tony-AJ/hybrid-rag-and-rlm.git && cd hybrid-rag-and-rlm
cp .env.example .env
```

Edit `.env`. These are the settings production needs:

| Setting | Value |
|---|---|
| `APP_ENV` | `prod` (forces auth on, debug routes off, JSON logs; refuses the mock model) |
| `LLM_PROVIDER`, `LLM_MODEL` | `groq`, `openai/gpt-oss-120b` (or `ollama` with `LLM_BASE_URL`) |
| `GROQ_API_KEY` | the provider key |
| `ADMIN_API_KEY` | a long random string, at least 16 characters (`python -c "import secrets; print(secrets.token_urlsafe(32))"`) |
| `LLM_FALLBACK_PROVIDER`, `LLM_FALLBACK_KEY_ENV` | optional second provider or account |
| `LLM_PRICE_INPUT_PER_MTOK`, `LLM_PRICE_OUTPUT_PER_MTOK` | the provider's current prices, for `cost_usd` |
| `BACKUP_INTERVAL_HOURS`, `BACKUP_KEEP` | 24 and 14 by default in the image |
| `RETENTION_DAYS` | how long conversations are kept (0 = forever) |

Then:

```bash
docker compose up -d --build                  # http://127.0.0.1:3000 on the host
docker compose ps                             # both "healthy"
DEPLOY_CHECK_KEY=<ADMIN_API_KEY> python scripts/deploy_check.py --url http://127.0.0.1:3000
```

Paths in `.env` (`DATABASE_URL`, `KB_STORE_DIR`, `UPLOAD_DIR`, …) are ignored in the
container: compose pins them under `/data`. `HTTP_BIND` (default `127.0.0.1`) and
`HTTP_PORT` (default `3000`) set where the frontend listens.

Open Gloss, choose **Use an access key**, and paste the admin key. Then add people under
**People** (or with `POST /api/v1/admin/users`, see [API.md](API.md)), so that day-to-day work
doesn't use the bootstrap key.

## 4. HTTPS

With a domain whose DNS points at the host, and ports 80 and 443 open:

```bash
DOMAIN=gloss.example.org ACME_EMAIL=ops@example.org PUBLIC_ORIGIN=https://gloss.example.org \
  docker compose -f docker-compose.yml -f deploy/compose.https.yml up -d
```

Caddy gets and renews the certificate and sends HSTS. The frontend is then no longer
published on 3000. `PUBLIC_ORIGIN` sets the allowed CORS origin. To use another TLS proxy or
a load balancer instead, point it at the frontend's port and pass `X-Forwarded-Proto`.

## 5. Secrets

- Secrets live only in `.env` on the host (`chmod 600 .env`), or in your platform's secret
  store passed as environment variables. They are never in an image. `.dockerignore`
  excludes `.env`, and `tests/test_deploy_files.py` checks that.
- The admin key and provider keys are read at startup. To rotate them, edit `.env` and run
  `docker compose up -d backend`.
- User API keys and sessions are stored as SHA-256 hashes. Passwords use scrypt.

## 6. Logs

- The backend writes JSON lines to stdout: one access line per request (method, path without
  the query string, status, time, request id) plus application events. Questions, answers and
  document text are left out unless `LOG_CONTENT=true`.
- Docker keeps 5 × 20 MB per backend container and 3 × 10 MB for the frontend:
  `docker compose logs -f backend`.
- To collect logs centrally, point Docker's logging driver (journald, fluentd, gelf, awslogs, …)
  at your collector in `docker-compose.yml`. Each response carries `X-Request-ID`, and the same
  id appears in the logs and the audit log.

## 7. Monitoring and alerting

| Signal | Where |
|---|---|
| Liveness | `GET /api/health` (no dependencies) |
| Readiness | `GET /api/ready`: model and stores loaded, DB migrated, worker alive, paths writable |
| Metrics | `GET /api/v1/admin/metrics` (admin; JSON or `?format=prometheus`): requests by group and status, p50/p95 over 5 min, model calls, errors and tokens, ingestion jobs and failures, storage bytes, free disk, memory, backup age |
| Alerts | `scripts/monitor.py`: exit code 0/1/2 plus a webhook post |

Run the monitor every five minutes from cron on any machine that can reach the site:

```cron
*/5 * * * * MONITOR_KEY=... ALERT_WEBHOOK_URL=https://hooks.slack.com/... \
  python /opt/hybrid-rag/scripts/monitor.py --url https://gloss.example.org --state /var/tmp/hrr-monitor.json
```

It alerts on: not ready, metrics unreadable, disk under 5 GB or over 90% used (critical);
any 5xx in the last 5 minutes, answer p95 over 30 s, failed ingestion jobs, a document waiting
over 10 minutes, more than 5 model errors since the last run, memory over 1.8 GB, or no backup
in 26 hours (warning). Every threshold is a flag. Prometheus can scrape the metrics endpoint
directly, using the admin key as a bearer token.

## 8. Backups

- The image takes a backup every 24 hours into the `app-backups` volume and keeps the newest
  14 (`BACKUP_INTERVAL_HOURS`, `BACKUP_KEEP`).
- Take one on demand, for example before an upgrade: `POST /api/v1/admin/backups` with
  `{"label": "before-v1.1.0"}`. A backup waits for the document being processed, so the
  vector store and files are never copied half-written. The database is copied with SQLite's
  online backup API.
- A backup on the same disk doesn't survive losing that disk. Copy the volume off the host
  regularly:
  `docker run --rm -v hybrid-rag_app-backups:/b -v "$PWD":/out alpine tar czf /out/backups.tgz -C /b .`
- Restoring is in [OPERATIONS.md](OPERATIONS.md#restore-from-a-backup). The staging test
  restores a backup in the container on every run.

## 9. Releases and rollback

**Staging.** `python scripts/stack_test.py` builds the images and deploys a separate stack
(project `hybrid-rag-staging`, port 3100, mock model, its own volumes). It runs the smoke check
(upload, ask with citation, delete, auth), a restart, a crash, a container rebuild, an online
backup, a restore, the monitor, and a provider outage, then removes the stack. CI runs it on
every push to `main` (job `stack`).

**Release.**

1. `main` is green in CI (backend, frontend, e2e, stack).
2. Tag the release: `git tag -a v1.1.0 -m "..." && git push origin v1.1.0`.
3. On the server, take a backup before the upgrade:
   `curl -X POST -H "Authorization: Bearer $ADMIN_API_KEY" -H "Content-Type: application/json" -d '{"label":"before-v1.1.0"}' https://gloss.example.org/api/v1/admin/backups`
4. Deploy the tag: `git fetch --tags && git checkout v1.1.0 && APP_VERSION=v1.1.0 docker compose up -d --build`.
   Pending database migrations run when the API starts. `/ready` reports the schema version.
5. Check: `python scripts/deploy_check.py --url https://gloss.example.org` and
   `python scripts/monitor.py --url https://gloss.example.org`.

**Rollback** (the new release fails its checks):

1. `git checkout v1.0.0` (the previous tag).
2. If the release migrated the database, the old code refuses to start on the newer schema
   ("database schema N is newer than this release"). Restore the backup from step 3 first; see
   [OPERATIONS.md](OPERATIONS.md#restore-from-a-backup). Anything written since that backup is
   lost, so roll back early.
3. `APP_VERSION=v1.0.0 docker compose up -d --build`, then run the same checks.

Images are tagged `hybrid-rag-backend:$APP_VERSION`, so the previous release's image is still
on the host and a rollback doesn't need a rebuild.

## 10. Not covered

- No managed or highly available setup: one host, one API process, SQLite. Postgres and
  several API processes need the job queue out of process (ADR-0002, ADR-0004).
- We haven't deployed to a public host: that needs a domain and a host account. Everything
  above is tested locally and in CI with the staging stack.
