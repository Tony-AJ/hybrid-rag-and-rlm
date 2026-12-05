"""Stage 10 step 1: the product LLM provider layer (no network: httpx.MockTransport)."""

import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, SettingsError, load_settings
from app.llm import providers as p

OK = {
    "model": "openai/gpt-oss-120b",
    "choices": [{"message": {"content": "ANSWER: MP-101."}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 120, "completion_tokens": 7},
}


def scripted(*responses):
    """A transport that returns the given responses (or raises given exceptions) in order."""
    seen = []

    def handler(request):
        seen.append(request)
        item = responses[min(len(seen) - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        status, body, headers = item if len(item) == 3 else (*item, {})
        content = body if isinstance(body, str) else json.dumps(body)
        return httpx.Response(status, text=content, headers=headers)

    return httpx.MockTransport(handler), seen


def provider(transport, name="groq", **kw):
    sleeps = []
    prov = p.ChatProvider(
        name,
        kw.pop("model", "openai/gpt-oss-120b"),
        api_key=kw.pop("api_key", "secret-key" if name == "groq" else None),
        reasoning_effort=kw.pop("reasoning_effort", "low"),
        transport=transport,
        sleep=sleeps.append,
        meter=p.UsageMeter(),
        **kw,
    )
    return prov, sleeps


def test_request_matches_the_research_request_and_usage_is_recorded():
    transport, seen = scripted((200, OK))
    prov, _ = provider(transport, max_tokens=512)
    out = prov.generate("Question?")
    body = json.loads(seen[0].content)
    assert body == {
        "model": "openai/gpt-oss-120b",
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [{"role": "user", "content": "Question?"}],
        "reasoning_effort": "low",
    }
    assert seen[0].url.path == "/openai/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer secret-key"
    assert (out.text, out.input_tokens, out.output_tokens, out.attempts) == ("ANSWER: MP-101.", 120, 7, 1)
    usage = prov.meter.snapshot()
    assert usage["totals"] == {"calls": 1, "input_tokens": 120, "output_tokens": 7, "errors": 0}


def test_ollama_has_no_key_and_no_reasoning_effort():
    transport, seen = scripted((200, OK))
    prov, _ = provider(transport, name="ollama", model="llama3.1:8b")
    prov.generate("q")
    assert "authorization" not in seen[0].headers
    assert "reasoning_effort" not in json.loads(seen[0].content)
    assert seen[0].url.host == "localhost" and seen[0].url.port == 11434


def test_transient_errors_are_retried_with_backoff():
    transport, seen = scripted((502, "bad gateway"), (503, "unavailable"), (200, OK))
    prov, sleeps = provider(transport, max_retries=2, backoff_s=0.5)
    assert prov.generate("q").attempts == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.parametrize(
    "failure, error",
    [
        ((503, "down"), p.TransientError),
        (httpx.ConnectError("refused"), p.TransientError),
        (httpx.ReadTimeout("slow"), p.ProviderTimeout),
    ],
    ids=["5xx", "connection", "timeout"],
)
def test_retries_are_bounded(failure, error):
    transport, seen = scripted(failure)
    prov, sleeps = provider(transport, max_retries=2)
    with pytest.raises(error):
        prov.generate("q")
    assert len(seen) == 3 and len(sleeps) == 2
    assert sum(prov.meter.snapshot()["providers"][0]["errors"].values()) == 1


def test_timeout_then_success():
    transport, _ = scripted(httpx.ReadTimeout("slow"), (200, OK))
    prov, _ = provider(transport)
    assert prov.generate("q").attempts == 2


def test_rate_limit_waits_for_the_hint():
    transport, seen = scripted((429, "slow down", {"retry-after": "2"}), (429, "Please try again in 1m2.5s"), (200, OK))
    prov, sleeps = provider(transport, max_rate_limit_wait_s=100)
    assert prov.generate("q").text.startswith("ANSWER")
    assert sleeps == [2.0, 62.5]


def test_rate_limit_beyond_the_cap_raises():
    transport, _ = scripted((429, "Rate limit reached ... per minute. Please try again in 50s"))
    prov, sleeps = provider(transport, max_rate_limit_wait_s=60)
    with pytest.raises(p.RateLimited) as info:
        prov.generate("q")
    assert sleeps == [50.0] and info.value.retry_after_s == 50.0


def test_daily_quota_stops_immediately():
    transport, seen = scripted((429, "Rate limit reached for model on tokens per day (TPD): Limit 200000"))
    prov, sleeps = provider(transport)
    with pytest.raises(p.QuotaExhausted):
        prov.generate("q")
    assert len(seen) == 1 and sleeps == []


@pytest.mark.parametrize(
    "status, body, error",
    [
        (400, {"error": {"code": "context_length_exceeded", "message": "too long"}}, p.ContextTooLong),
        (413, "Request too large for model", p.ContextTooLong),
        (401, "invalid api key", p.ProviderUnavailable),
        (403, "forbidden", p.ProviderUnavailable),
        (404, "model not found", p.ProviderUnavailable),
        (400, "bad request", p.ProviderUnavailable),
        (200, "not json", p.MalformedResponse),
        (200, {"choices": []}, p.MalformedResponse),
        (200, {"choices": [{"message": {"content": ["x"]}}]}, p.MalformedResponse),
    ],
)
def test_non_retryable_failures(status, body, error):
    transport, seen = scripted((status, body))
    prov, sleeps = provider(transport)
    with pytest.raises(error):
        prov.generate("q")
    assert len(seen) == 1 and sleeps == []


def test_empty_content_is_an_empty_completion():
    transport, _ = scripted((200, {"choices": [{"message": {"content": None}}]}))
    prov, _ = provider(transport)
    out = prov.generate("q")
    assert out.text == "" and out.input_tokens == 0


def test_health():
    models = {"data": [{"id": "openai/gpt-oss-120b"}, {"id": "x"}]}
    assert provider(scripted((200, models))[0])[0].health()["ok"] is True
    missing = provider(scripted((200, {"data": [{"id": "x"}]}))[0])[0].health()
    assert missing["ok"] is False and "not available" in missing["error"]
    assert provider(scripted((401, "no"))[0])[0].health()["error"] == "credential rejected"
    down = provider(scripted(httpx.ConnectError("refused"))[0])[0].health()
    assert down["ok"] is False and "unreachable" in down["error"]


def test_the_key_never_leaves_the_provider():
    prov, _ = provider(scripted((200, {"data": []}))[0])
    assert "secret-key" not in json.dumps(prov.describe()) + json.dumps(prov.health())


def test_fallback_on_provider_errors_only():
    primary, _ = provider(scripted((429, "tokens per day (TPD)"))[0])
    backup, _ = provider(scripted((200, OK))[0], name="ollama", model="llama3.1:8b")
    out = p.FallbackProvider([primary, backup]).generate("q")
    assert out.provider == "ollama" and out.fallback_from == ["groq/openai/gpt-oss-120b: quota_exhausted"]

    long_prompt, _ = provider(scripted((400, "context_length_exceeded"))[0])
    unused, seen = scripted((200, OK))
    with pytest.raises(p.ContextTooLong):
        p.FallbackProvider([long_prompt, provider(unused)[0]]).generate("q")
    assert seen == []

    first, _ = provider(scripted((401, "no"))[0])
    second, _ = provider(scripted((503, "down"))[0], max_retries=0)
    with pytest.raises(p.TransientError):
        p.FallbackProvider([first, second]).generate("q")


def test_mock_provider():
    mock = p.MockProvider(meter=p.UsageMeter())
    out = mock.generate("Question: q\nEvidence:\n[1] (a) Alder Vale has 3 platforms. It opened.\nreply ANSWER: x")
    assert out.text == "ANSWER: Alder Vale has 3 platforms."
    assert p.MockProvider(script=["SEARCH: more", "ANSWER: done"]).generate("x").text == "SEARCH: more"
    assert p.MockProvider().generate("no evidence").text == "INSUFFICIENT EVIDENCE"


def test_build(monkeypatch):
    monkeypatch.setattr(p, "resolve_key", lambda name: None)
    with pytest.raises(p.ProviderUnavailable, match="GROQ_API_KEY"):
        p.build("groq")
    with pytest.raises(p.ProviderUnavailable, match="research route only"):
        p.build("anthropic")
    assert isinstance(p.build("mock"), p.MockProvider)
    assert p.build("ollama").model == "llama3.1:8b"
    monkeypatch.setattr(p, "resolve_key", lambda name: f"key-of-{name}")
    assert p.build("groq").model == "openai/gpt-oss-120b"
    settings = replace(
        Settings(), llm_provider="groq", llm_fallback_provider="groq", llm_fallback_key_env="GROQ_API_KEY_2"
    )
    chain = p.from_settings(settings)
    assert isinstance(chain, p.FallbackProvider) and chain.providers[1].api_key == "key-of-GROQ_API_KEY_2"


def test_settings_validation():
    assert load_settings({"LLM_PROVIDER": "ollama"}).llm_provider == "ollama"
    for env in (
        {"LLM_FALLBACK_PROVIDER": "nope"},
        {"LLM_MAX_RETRIES": "-1"},
        {"LLM_FALLBACK_KEY_ENV": "bad name!"},
    ):
        with pytest.raises(SettingsError):
            load_settings(env)
    assert load_settings({"APP_ENV": "prod", "LLM_PROVIDER": "groq"}).enable_debug_routes is False
    assert load_settings({"APP_ENV": "prod", "LLM_PROVIDER": "groq", "ENABLE_DEBUG_ROUTES": "true"}).enable_debug_routes


def test_llm_endpoints(monkeypatch):
    from app import config, dependencies
    from app.main import app

    dependencies.set_llm(p.MockProvider())
    try:
        http = TestClient(app)
        health = http.get("/llm/health").json()
        assert health["health"]["ok"] and health["configured"]["provider"] == "mock"
        assert "totals" in http.get("/llm/usage").json()
        monkeypatch.setattr(config, "get_settings", lambda: replace(Settings(), enable_debug_routes=False))
        monkeypatch.setattr(dependencies, "get_settings", lambda: replace(Settings(), enable_debug_routes=False))
        assert http.get("/llm/usage").status_code == 404
        assert http.post("/retrieval/debug", json={"query": "x"}).status_code == 404
    finally:
        dependencies.set_llm(None)
