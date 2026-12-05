# ADR-0005: Configuration from environment variables only, validated at startup

Status: accepted, 2026-12-05

## Decision

- `app/config.py` defines every setting: its name, type, default and validation.
  No other application module reads `os.environ` for configuration.
- Values come from the process environment. Locally, the repository's `.env` file
  fills in values the environment does not set.
- There are three profiles (`APP_ENV`):
  - `dev`: research routes on, text logs;
  - `test`: temporary stores, research routes off;
  - `prod`: JSON logs and research routes off. It refuses to start with the mock
    provider or with wildcard CORS.
- An invalid value stops startup with an error naming every problem.
- Secrets (provider keys) are not settings. They are read where used, and are never
  logged or returned.
- `.env` is never copied into an image (`.dockerignore`; compose uses `env_file`).
- Defaults equal the frozen research configuration: top-k 5, depth 2, loop bounds
  3/3, 512 tokens, temperature 0 and `all-MiniLM-L6-v2`. An unconfigured deployment
  therefore behaves as the validated system.
- A test fails if any setting is missing from `.env.example`.

## Consequences

Each new setting must be added in three places: the dataclass, `.env.example` and,
if it has constraints, `validate()`.
