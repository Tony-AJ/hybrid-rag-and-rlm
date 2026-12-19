"""Application settings, read from environment variables only.

Every tunable the application uses is defined here, with its variable name, its
default, and the check it must pass. Nothing else in `app/` reads `os.environ`
for configuration. `.env.example` lists every variable.

Profiles (`APP_ENV`):
  dev   defaults below; research routes on; text logs
  test  research routes off; stores default under a temp dir unless set
  prod  research routes off; JSON logs; refuses to start with the mock provider
        or with wildcard CORS

Secrets (provider API keys) are not settings. They are read where used, by
`app.llm.providers.resolve_key` (product) or `rlm.providers.resolve_key` (research),
and are never logged or returned by an endpoint.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
PROFILES = ("dev", "test", "prod")
PROVIDERS = ("mock", "groq", "ollama", "anthropic", "google")  # product path: mock, groq, ollama


def _dotenv(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    from dotenv import dotenv_values

    return {key: value for key, value in dotenv_values(path).items() if value is not None}


class SettingsError(ValueError):
    """A setting is missing, malformed or inconsistent with its profile."""


def _bool(raw: str, name: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise SettingsError(f"{name} must be a boolean (true/false), got {raw!r}")


@dataclass(frozen=True)
class Settings:
    # Profile and logging
    app_env: str = "dev"
    log_level: str = "INFO"
    log_format: str = "text"  # text | json

    # Storage
    vector_db_path: str = str(ROOT / "db" / "chroma_db_service")
    graph_db_path: str = str(ROOT / "db" / "graph_data_service.json")
    upload_dir: str = str(ROOT / "vector_db" / "books")
    max_upload_mb: int = 25
    database_url: str = "sqlite:///db/app.sqlite3"  # metadata store (ADR-0002)
    kb_store_dir: str = str(ROOT / "db" / "kb_chroma")  # per-knowledge-base vector collections
    # Backups (Stage 16): where POST /v1/admin/backups and the schedule write, how often, how many kept
    backup_dir: str = str(ROOT / "backups")
    backup_interval_hours: float = 0.0  # 0: no scheduled backups (take them with the API or scripts/backup.py)
    backup_keep: int = 14  # newest backups kept by the schedule and the API; 0 keeps all

    # Ingestion (Stage 8)
    ingestion_worker_enabled: bool = True  # in-process job worker (ADR-0004)
    graph_extractor: str = "rule"  # rule | llm

    # Embedding and chunking
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    chunk_size: int = 400
    chunk_overlap: int = 40

    # Retrieval (frozen research configuration: no_hop0_graph, top 5, depth 2)
    retrieval_top_k: int = 5
    retrieval_max_depth: int = 2

    # Answer generation
    llm_provider: str = "mock"
    llm_model: str = ""  # empty: provider default
    llm_temperature: float = 0.0
    llm_max_tokens: int = 512
    llm_reasoning_effort: str = "low"
    llm_timeout_s: float = 60.0
    llm_base_url: str = ""  # empty: provider default (Groq cloud, Ollama on localhost:11434)
    llm_max_retries: int = 2  # transient errors and timeouts
    llm_rate_limit_max_wait_s: float = 90.0  # total wait for per-minute limits in one call
    llm_fallback_provider: str = ""  # empty: no fallback
    llm_fallback_model: str = ""
    llm_fallback_base_url: str = ""
    llm_fallback_key_env: str = ""  # name of the env var holding the fallback key (another account)

    # RLM loop bounds (loop 1.7)
    rlm_max_steps: int = 3
    rlm_max_retrievals: int = 3
    # Cost (Stage 15): token budgets per question (a call that would pass them is not made) and the
    # model's price per million tokens in USD, for the cost estimate on each answer (0 = not set)
    question_max_input_tokens: int = 24000
    question_max_output_tokens: int = 4000
    llm_price_input_per_mtok: float = 0.0
    llm_price_output_per_mtok: float = 0.0
    llm_mock_latency_ms: int = 0  # the mock provider waits this long per call (load tests); prod refuses mock

    # Feature flags
    verifier_enabled: bool = True  # answer checks on (gate, relver, ambiguity, conflicts)
    relation_verify: bool = True  # relver-1.1 step of the checks (R2'b: blocks wrong relations)
    enable_research_routes: bool = True  # /rlm benchmark and experiment endpoints
    # Access (Stage 11): API keys, rate limits. The bootstrap admin key is ADMIN_API_KEY (env or .env, never a setting).
    auth_enabled: bool = False  # forced on in prod
    rate_limit_per_min: int = 600  # requests per minute per caller on the product API; 0 = off
    rate_limit_model_per_min: int = 30  # model-calling requests (answers, ask) per minute per caller; 0 = off
    # Accounts (Stage 13): email and password sign-in, sessions, lockout
    allow_signup: bool = False  # POST /v1/auth/register open to anyone; otherwise an admin creates users
    session_ttl_hours: int = 168  # a sign-in session lasts this long
    login_max_failures: int = 5  # failed sign-ins in a row before the account is locked
    login_lockout_min: int = 15  # how long the lock lasts
    rate_limit_login_per_min: int = 10  # sign-in and sign-up attempts per minute per client address; 0 = off
    # Privacy (Stage 13): what is kept, and for how long
    log_content: bool = False  # questions and document text in application logs (off: ids and sizes only)
    retention_days: int = 0  # conversations, traces and feedback older than this are purged; 0 keeps them
    audit_retention_days: int = 365  # audit events older than this are purged; 0 keeps them

    trace_store: bool = True  # persist answer traces (prompts, steps, decisions) for /traces
    trace_max_rows: int = 5000  # oldest traces are pruned beyond this
    enable_debug_routes: bool = True  # /traces, /llm, /retrieval/debug (off in prod unless set)

    # HTTP
    cors_origins: Tuple[str, ...] = field(
        default=(
            "http://localhost:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:3001",
            "http://frontend:80",
        )
    )
    request_timeout_s: float = 120.0

    def public(self) -> Dict[str, Any]:
        """Settings safe to expose (no secrets are stored here, paths included for ops)."""
        data = asdict(self)
        data["cors_origins"] = list(self.cors_origins)
        return data


# Environment variable name for each field is its upper-case name.
ENV_NAMES = {f.name: f.name.upper() for f in fields(Settings)}


def load_settings(env: Optional[Mapping[str, str]] = None) -> Settings:
    """Build Settings from an environment mapping and validate.

    Default mapping: the repository's `.env` file (if any) overlaid by the real
    environment, which always wins.
    """
    if env is None:
        env = {**_dotenv(ROOT / ".env"), **os.environ}
    profile = env.get("APP_ENV", "dev").strip().lower()
    if profile not in PROFILES:
        raise SettingsError(f"APP_ENV must be one of {PROFILES}, got {profile!r}")

    defaults = Settings()
    values: Dict[str, Any] = {"app_env": profile}
    if profile != "dev":
        values["enable_research_routes"] = False
    if profile == "prod":
        values["log_format"] = "json"
        values["enable_debug_routes"] = False
        values["auth_enabled"] = True
    if profile == "test":
        scratch = Path(tempfile.gettempdir()) / "hybrid-rag-test"
        values.update(
            vector_db_path=str(scratch / "chroma"),
            graph_db_path=str(scratch / "graph.json"),
            upload_dir=str(scratch / "uploads"),
            database_url=f"sqlite:///{(scratch / 'app.sqlite3').as_posix()}",
            kb_store_dir=str(scratch / "kb_chroma"),
            backup_dir=str(scratch / "backups"),
            ingestion_worker_enabled=False,
        )

    for f in fields(Settings):
        if f.name == "app_env":
            continue
        raw = env.get(ENV_NAMES[f.name])
        if raw is None or raw.strip() == "":
            continue
        default = getattr(defaults, f.name)
        try:
            if isinstance(default, bool):
                values[f.name] = _bool(raw, ENV_NAMES[f.name])
            elif isinstance(default, int):
                values[f.name] = int(raw)
            elif isinstance(default, float):
                values[f.name] = float(raw)
            elif isinstance(default, tuple):
                values[f.name] = tuple(item.strip() for item in raw.split(",") if item.strip())
            else:
                values[f.name] = raw.strip()
        except ValueError as exc:
            raise SettingsError(f"{ENV_NAMES[f.name]}: cannot parse {raw!r} ({exc})") from exc

    settings = Settings(**{**asdict(defaults), **values})
    validate(settings)
    return settings


def validate(s: Settings) -> None:
    problems = []
    if s.log_level.upper() not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        problems.append(f"LOG_LEVEL {s.log_level!r} is not a logging level")
    if s.log_format not in ("text", "json"):
        problems.append("LOG_FORMAT must be text or json")
    if s.llm_provider not in PROVIDERS:
        problems.append(f"LLM_PROVIDER must be one of {PROVIDERS}")
    if s.llm_fallback_provider and s.llm_fallback_provider not in PROVIDERS:
        problems.append(f"LLM_FALLBACK_PROVIDER must be empty or one of {PROVIDERS}")
    if s.llm_max_retries < 0 or s.llm_rate_limit_max_wait_s < 0:
        problems.append("LLM_MAX_RETRIES and LLM_RATE_LIMIT_MAX_WAIT_S must be >= 0")
    if s.llm_fallback_key_env and not s.llm_fallback_key_env.replace("_", "").isalnum():
        problems.append("LLM_FALLBACK_KEY_ENV must be an environment variable name")
    if not s.database_url.startswith("sqlite:///"):
        problems.append("DATABASE_URL must be sqlite:///<path> (Postgres arrives with multi-user, ADR-0002)")
    if s.graph_extractor not in ("rule", "llm"):
        problems.append("GRAPH_EXTRACTOR must be rule or llm")
    if s.llm_reasoning_effort not in ("low", "medium", "high"):
        problems.append("LLM_REASONING_EFFORT must be low, medium or high")
    for name in (
        "max_upload_mb",
        "embedding_dim",
        "chunk_size",
        "retrieval_top_k",
        "llm_max_tokens",
        "rlm_max_steps",
        "rlm_max_retrievals",
        "question_max_input_tokens",
        "question_max_output_tokens",
    ):
        if getattr(s, name) <= 0:
            problems.append(f"{ENV_NAMES[name]} must be positive")
    for name in ("rlm_max_steps", "rlm_max_retrievals"):
        if getattr(s, name) > 10:
            problems.append(f"{ENV_NAMES[name]} must be <= 10 (each step can call the model)")
    if s.backup_interval_hours < 0 or s.backup_keep < 0:
        problems.append("BACKUP_INTERVAL_HOURS and BACKUP_KEEP must be >= 0")
    if s.llm_mock_latency_ms < 0:
        problems.append("LLM_MOCK_LATENCY_MS must be >= 0")
    if s.llm_price_input_per_mtok < 0 or s.llm_price_output_per_mtok < 0:
        problems.append("LLM_PRICE_INPUT_PER_MTOK and LLM_PRICE_OUTPUT_PER_MTOK must be >= 0 (0 means not set)")
    if s.rate_limit_per_min < 0 or s.rate_limit_model_per_min < 0:
        problems.append("RATE_LIMIT_PER_MIN and RATE_LIMIT_MODEL_PER_MIN must be >= 0 (0 turns the limit off)")
    if not 0 < s.session_ttl_hours <= 24 * 90:
        problems.append("SESSION_TTL_HOURS must be between 1 and 2160 (90 days)")
    if s.login_max_failures < 1 or s.login_lockout_min < 1 or s.rate_limit_login_per_min < 0:
        problems.append("LOGIN_MAX_FAILURES and LOGIN_LOCKOUT_MIN must be >= 1; RATE_LIMIT_LOGIN_PER_MIN >= 0")
    if s.retention_days < 0 or s.audit_retention_days < 0:
        problems.append("RETENTION_DAYS and AUDIT_RETENTION_DAYS must be >= 0 (0 keeps everything)")
    if s.trace_max_rows < 0:
        problems.append("TRACE_MAX_ROWS must be >= 0 (0 keeps every trace)")
    if not 0 <= s.chunk_overlap < s.chunk_size:
        problems.append("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
    if s.retrieval_max_depth < 0:
        problems.append("RETRIEVAL_MAX_DEPTH must be >= 0")
    if not 0.0 <= s.llm_temperature <= 2.0:
        problems.append("LLM_TEMPERATURE must be within [0, 2]")
    for name in ("llm_timeout_s", "request_timeout_s"):
        if getattr(s, name) <= 0:
            problems.append(f"{ENV_NAMES[name]} must be positive")
    if s.app_env == "prod":
        if s.llm_provider == "mock":
            problems.append("APP_ENV=prod requires a real LLM_PROVIDER (not mock)")
        if not s.auth_enabled:
            problems.append("APP_ENV=prod requires AUTH_ENABLED=true")
        if "*" in s.cors_origins:
            problems.append("APP_ENV=prod does not allow wildcard CORS_ORIGINS")
    if problems:
        raise SettingsError("; ".join(problems))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def reset_settings() -> None:
    """Forget cached settings (tests change the environment between cases)."""
    get_settings.cache_clear()
