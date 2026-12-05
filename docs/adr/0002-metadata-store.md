# ADR-0002: SQLite first for metadata, behind a repository interface; Postgres for multi-user

Status: accepted, 2026-12-05

## Context

The product needs to persist knowledge bases, documents, ingestion jobs and,
later, users and audit records (Stages 8, 12 and 13). Today nothing is persisted
except the vector and graph stores. Deployment is one container plus a volume.

## Options

- **SQLite.** Zero operations, one file on the existing volume, transactional,
  enough for one instance. Writes are serialised, and the database cannot be
  shared across replicas.
- **Postgres.** Concurrent writers, several replicas, managed backups, and
  row-level isolation for multi-tenancy. It adds a service to run and to back up.

## Decision

Start with SQLite, accessed only through repository interfaces (`KnowledgeBaseRepo`,
`DocumentRepo`, `JobRepo`) written in portable SQL with explicit migrations. Move
to Postgres when the first of these happens: a second app replica, or
multi-user authentication (Stage 12). The configuration key is `DATABASE_URL`,
added in Stage 8.

## Consequences

- Stage 8 ships without new infrastructure.
- The repository layer must not use SQLite-only features. Migrations are tested
  on both engines once Postgres arrives.
