"""Stage 7 foundation: settings, health/readiness, request ids, error schema, uploads.

None of these tests builds the retrieval service (no embedding model download):
the TestClient is used without its context manager, so the lifespan does not run.
"""

import io
import json
import logging

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from app import dependencies, observability
from app.config import Settings, SettingsError, load_settings

# ------------------------------------------------------------------ settings


def test_defaults_match_frozen_research_configuration():
    s = load_settings({})
    assert s.app_env == "dev"
    assert s.embedding_model == "sentence-transformers/all-MiniLM-L6-v2" and s.embedding_dim == 384
    assert (s.retrieval_top_k, s.retrieval_max_depth) == (5, 2)
    assert (s.rlm_max_steps, s.rlm_max_retrievals, s.llm_max_tokens, s.llm_temperature) == (3, 3, 512, 0.0)
    assert (s.chunk_size, s.chunk_overlap) == (400, 40)
    assert s.enable_research_routes and s.verifier_enabled


def test_environment_overrides_and_types():
    s = load_settings(
        {
            "CHUNK_SIZE": "800",
            "CHUNK_OVERLAP": "80",
            "VERIFIER_ENABLED": "false",
            "LLM_TEMPERATURE": "0.2",
            "CORS_ORIGINS": "https://a.example, https://b.example",
            "LLM_MODEL": "  ",
            "VECTOR_DB_PATH": "/data/chroma",
        }
    )
    assert (s.chunk_size, s.chunk_overlap, s.verifier_enabled, s.llm_temperature) == (800, 80, False, 0.2)
    assert s.cors_origins == ("https://a.example", "https://b.example")
    assert s.llm_model == "" and s.vector_db_path == "/data/chroma"


@pytest.mark.parametrize(
    "env, fragment",
    [
        ({"APP_ENV": "staging"}, "APP_ENV"),
        ({"CHUNK_SIZE": "abc"}, "CHUNK_SIZE"),
        ({"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "100"}, "CHUNK_OVERLAP"),
        ({"VERIFIER_ENABLED": "maybe"}, "VERIFIER_ENABLED"),
        ({"LLM_PROVIDER": "openai"}, "LLM_PROVIDER"),
        ({"RETRIEVAL_TOP_K": "0"}, "RETRIEVAL_TOP_K"),
        ({"APP_ENV": "prod"}, "mock"),
        ({"APP_ENV": "prod", "LLM_PROVIDER": "groq", "CORS_ORIGINS": "*"}, "wildcard"),
    ],
)
def test_invalid_settings_are_rejected(env, fragment):
    with pytest.raises(SettingsError, match=fragment):
        load_settings(env)


def test_profiles():
    test = load_settings({"APP_ENV": "test"})
    assert not test.enable_research_routes and "hybrid-rag-test" in test.vector_db_path
    prod = load_settings({"APP_ENV": "prod", "LLM_PROVIDER": "groq"})
    assert prod.log_format == "json" and not prod.enable_research_routes
    assert load_settings(
        {"APP_ENV": "prod", "LLM_PROVIDER": "groq", "ENABLE_RESEARCH_ROUTES": "true"}
    ).enable_research_routes


def test_every_setting_is_documented_in_env_example():
    from pathlib import Path

    from app.config import ENV_NAMES

    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    missing = [name for name in [*ENV_NAMES.values()] if f"{name}=" not in example]
    assert not missing, f"undocumented settings: {missing}"


# ------------------------------------------------------------------ HTTP foundation


@pytest.fixture(scope="module")
def client():
    from app.main import app

    dependencies.reset_service()
    # No context manager: the lifespan (model load) does not run. Routes that depend on
    # the service get a stub, so request validation can be exercised without stores.
    app.dependency_overrides[dependencies.get_service] = lambda: None
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_is_dependency_free(client):
    response = client.get("/health")
    assert response.status_code == 200 and response.json()["status"] == "ok"


def test_ready_is_503_until_the_service_is_built(client):
    response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready" and body["checks"]["service"]["ok"] is False


def test_request_id_is_generated_or_propagated(client):
    generated = client.get("/health").headers["X-Request-ID"]
    assert len(generated) == 16
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    unsafe = client.get("/health", headers={"X-Request-ID": "bad id\nInjected: x"}).headers["X-Request-ID"]
    assert unsafe != "bad id\nInjected: x" and len(unsafe) == 16


def test_error_schema_for_http_and_validation_errors(client):
    missing = client.get("/no-such-route", headers={"X-Request-ID": "req-1"})
    assert missing.status_code == 404
    assert missing.json() == {"error": {"code": "not_found", "message": "Not Found", "request_id": "req-1"}}

    invalid = client.post("/search/vector", json={"query_text": "x", "top_k": "many"})
    assert invalid.status_code == 422
    error = invalid.json()["error"]
    assert error["code"] == "validation_error" and error["details"]


def test_json_log_lines_carry_the_request_id():
    record = logging.LogRecord("app", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    token = observability.request_id_var.set("rid-9")
    try:
        observability.RequestIdFilter().filter(record)
    finally:
        observability.request_id_var.reset(token)
    line = json.loads(observability.JsonFormatter().format(record))
    assert line["message"] == "hello world" and line["request_id"] == "rid-9" and line["level"] == "INFO"


# ------------------------------------------------------------------ uploads


class _UploadOnly:
    """HybridRetrievalService.save_upload without building stores."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.books_dir = settings.upload_dir


def _upload(name: str, size: int = 10) -> UploadFile:
    return UploadFile(file=io.BytesIO(b"%PDF" + b"0" * size), filename=name)


def test_upload_names_cannot_escape_the_upload_dir(tmp_path):
    from app.service import HybridRetrievalService, UploadRejected

    service = _UploadOnly(load_settings({"UPLOAD_DIR": str(tmp_path / "up"), "MAX_UPLOAD_MB": "1"}))
    (tmp_path / "up").mkdir()
    save = HybridRetrievalService.save_upload

    for name in ("../../evil.pdf", "..\\..\\evil.pdf", "/etc/evil.pdf"):
        path = save(service, _upload(name))
        assert path == str(tmp_path / "up" / "evil.pdf")
    assert not (tmp_path / "evil.pdf").exists()

    for bad in ("", ".hidden.pdf", "notes.txt"):
        with pytest.raises(UploadRejected):
            save(service, _upload(bad))
    with pytest.raises(UploadRejected, match="MAX_UPLOAD_MB"):
        save(service, _upload("big.pdf", size=2 * 1024 * 1024))
    assert not (tmp_path / "up" / "big.pdf").exists()
