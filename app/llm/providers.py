"""LLM provider layer for the product path (Stage 10 step 1).

One HTTP client for every OpenAI-compatible chat endpoint (Groq, Ollama's `/v1`,
any other compatible server), a deterministic mock, and a fallback chain. The
research providers (`rlm/providers.py`) are frozen and are not imported here
(ADR-0001). The request body is the one the research runs sent: one user message,
`temperature`, `max_tokens` and, for Groq, `reasoning_effort`.

Failure handling, each a distinct exception so callers can react correctly:

    ProviderUnavailable  no key, bad key (401/403), unknown model (404), bad base URL
    ContextTooLong       the prompt does not fit the model's context window
    RateLimited          per-minute limit still hit after the allowed waits
    QuotaExhausted       per-day quota: retrying in this request cannot help
    ProviderTimeout      every attempt timed out
    TransientError       connection errors or 5xx after the retries
    MalformedResponse    a 2xx answer without a usable completion

Transient errors and timeouts are retried with exponential backoff; a per-minute
rate limit is waited out using the provider's Retry-After or "try again in"
hint, within a cap. API keys are read from the environment (or `.env`) where
used and never logged or returned.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import httpx

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
}
KEY_ENV = {"groq": "GROQ_API_KEY"}
DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "ollama": "llama3.1:8b"}
RATE_LIMIT_MAX_WAITS = 6
REASONING_EFFORT_PROVIDERS = {"groq"}
PRODUCT_PROVIDERS = ("mock", "groq", "ollama")
CONTEXT_MARKERS = (
    "context_length_exceeded",
    "context length",
    "maximum context",
    "context window",
    "too many tokens",
    "prompt is too long",
    "reduce the length",
    "request too large",
)


# ================================ Errors ====================================


class LLMError(RuntimeError):
    kind = "error"

    def __init__(self, message: str, provider: str = "", status: Optional[int] = None):
        super().__init__(message)
        self.provider = provider
        self.status = status


class ProviderUnavailable(LLMError):
    kind = "unavailable"


class ContextTooLong(LLMError):
    kind = "context_too_long"


class RateLimited(LLMError):
    kind = "rate_limited"

    def __init__(self, message: str, provider: str = "", retry_after_s: Optional[float] = None):
        super().__init__(message, provider, 429)
        self.retry_after_s = retry_after_s


class QuotaExhausted(LLMError):
    kind = "quota_exhausted"


class ProviderTimeout(LLMError):
    kind = "timeout"


class TransientError(LLMError):
    kind = "transient"


class MalformedResponse(LLMError):
    kind = "malformed_response"


# Errors after which another provider may succeed.
FALLBACK_ON = (ProviderUnavailable, RateLimited, QuotaExhausted, ProviderTimeout, TransientError, MalformedResponse)


# ================================ Records ===================================


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    attempts: int = 1
    finish_reason: Optional[str] = None
    fallback_from: List[str] = field(default_factory=list)

    def record(self) -> Dict[str, Any]:
        return asdict(self)


class UsageMeter:
    """Calls, tokens, latency and errors per provider/model; thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.rows: Dict[str, Dict[str, Any]] = {}

    def _row(self, provider: str, model: str) -> Dict[str, Any]:
        key = f"{provider}/{model}"
        return self.rows.setdefault(
            key,
            {
                "provider": provider,
                "model": model,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_ms": 0.0,
                "errors": {},
            },
        )

    def success(self, c: Completion) -> None:
        with self._lock:
            row = self._row(c.provider, c.model)
            row["calls"] += 1
            row["input_tokens"] += c.input_tokens
            row["output_tokens"] += c.output_tokens
            row["latency_ms"] = round(row["latency_ms"] + c.latency_ms, 3)

    def failure(self, provider: str, model: str, kind: str) -> None:
        with self._lock:
            errors = self._row(provider, model)["errors"]
            errors[kind] = errors.get(kind, 0) + 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            rows = json.loads(json.dumps(list(self.rows.values())))
        return {
            "providers": rows,
            "totals": {
                "calls": sum(r["calls"] for r in rows),
                "input_tokens": sum(r["input_tokens"] for r in rows),
                "output_tokens": sum(r["output_tokens"] for r in rows),
                "errors": sum(sum(r["errors"].values()) for r in rows),
            },
        }


USAGE = UsageMeter()


# ================================ Keys ======================================


def resolve_key(name: str) -> Optional[str]:
    """An API key from the environment, else from the repository `.env`. Never logged."""
    value = os.environ.get(name)
    if value and value.strip():
        return value.strip()
    path = ROOT / ".env"
    if path.exists():
        from dotenv import dotenv_values

        value = dotenv_values(path).get(name)
        if value and value.strip():
            return value.strip()
    return None


def retry_after_seconds(headers: httpx.Headers, body: str) -> Optional[float]:
    """Seconds the provider asks us to wait, from Retry-After or a "try again in" hint."""
    raw = headers.get("retry-after")
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    match = re.search(r"try again in (?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", body)
    if match and (match.group(1) or match.group(2)):
        seconds = float(match.group(1) or 0) * 60
        if match.group(2):
            seconds += float(match.group(2)) / (1000 if match.group(3) == "ms" else 1)
        return seconds
    return None


def is_daily_quota(body: str) -> bool:
    text = body.lower()
    return "per day" in text or "perday" in text or "tokens per day" in text or "(tpd)" in text or "(rpd)" in text


# ================================ Providers =================================


class ChatProvider:
    """An OpenAI-compatible `/chat/completions` endpoint over httpx."""

    def __init__(
        self,
        name: str,
        model: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        reasoning_effort: Optional[str] = None,
        timeout_s: float = 60.0,
        max_retries: int = 2,
        max_rate_limit_wait_s: float = 90.0,
        backoff_s: float = 1.0,
        transport: Optional[httpx.BaseTransport] = None,
        sleep: Callable[[float], None] = time.sleep,
        meter: Optional[UsageMeter] = None,
    ):
        if not model:
            raise ProviderUnavailable(f"no model configured for {name}; set LLM_MODEL", name)
        self.name = name
        self.model = model
        self.base_url = (base_url or DEFAULT_BASE_URLS.get(name) or "").rstrip("/")
        if not self.base_url:
            raise ProviderUnavailable(f"no base URL for provider {name}; set LLM_BASE_URL", name)
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort if name in REASONING_EFFORT_PROVIDERS else None
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_rate_limit_wait_s = max_rate_limit_wait_s
        self.backoff_s = backoff_s
        self.sleep = sleep
        self.meter = meter or USAGE
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=self.base_url, headers=headers, timeout=httpx.Timeout(timeout_s), transport=transport
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
        }

    def body(self, prompt: str) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    # ------------------------------------------------------------ health
    def health(self) -> Dict[str, Any]:
        """Reachability, credential and model availability; never raises."""
        started = time.perf_counter()
        out: Dict[str, Any] = {"provider": self.name, "model": self.model}
        try:
            response = self._client.get("/models")
            out["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            if response.status_code in (401, 403):
                return {**out, "ok": False, "error": "credential rejected"}
            response.raise_for_status()
            ids = [m.get("id") for m in response.json().get("data", [])]
            if self.model not in ids:
                return {**out, "ok": False, "error": f"model not available ({len(ids)} models visible)"}
            return {**out, "ok": True}
        except (httpx.HTTPError, ValueError) as exc:
            return {**out, "ok": False, "error": f"{type(exc).__name__}: unreachable or invalid response"}

    # ---------------------------------------------------------- generate
    def generate(self, prompt: str) -> Completion:
        attempts = 0
        waited, rate_waits = 0.0, 0
        last: Optional[LLMError] = None
        while True:
            attempts += 1
            started = time.perf_counter()
            try:
                response = self._client.post("/chat/completions", json=self.body(prompt))
            except httpx.TimeoutException:
                last = ProviderTimeout(f"{self.name} did not answer within {self.timeout_s:g} s", self.name)
            except httpx.TransportError as exc:
                last = TransientError(f"{self.name} connection failed: {type(exc).__name__}", self.name)
            else:
                latency = (time.perf_counter() - started) * 1000
                outcome = self._interpret(response, latency, attempts)
                if isinstance(outcome, Completion):
                    self.meter.success(outcome)
                    return outcome
                if isinstance(outcome, RateLimited):
                    wait = outcome.retry_after_s if outcome.retry_after_s is not None else 2.0 * attempts
                    if rate_waits < RATE_LIMIT_MAX_WAITS and waited + wait <= self.max_rate_limit_wait_s:
                        waited += wait
                        rate_waits += 1
                        self.sleep(wait)
                        continue
                    self.meter.failure(self.name, self.model, outcome.kind)
                    raise outcome
                if not isinstance(outcome, TransientError):
                    self.meter.failure(self.name, self.model, outcome.kind)
                    raise outcome
                last = outcome
            if attempts > self.max_retries:
                self.meter.failure(self.name, self.model, last.kind)
                raise last
            self.sleep(self.backoff_s * (2 ** (attempts - 1)))

    def _interpret(self, response: httpx.Response, latency_ms: float, attempts: int):
        status, text = response.status_code, response.text[:2000]
        if status == 429:
            if is_daily_quota(text):
                return QuotaExhausted(f"{self.name} daily quota reached", self.name, status)
            return RateLimited(
                f"{self.name} rate limit reached", self.name, retry_after_seconds(response.headers, text)
            )
        if status in (400, 413, 422) and any(m in text.lower() for m in CONTEXT_MARKERS):
            return ContextTooLong(f"the prompt does not fit {self.model}'s context window", self.name, status)
        if status in (401, 403):
            return ProviderUnavailable(f"{self.name} rejected the credential", self.name, status)
        if status == 404:
            return ProviderUnavailable(
                f"{self.name} has no model {self.model!r} (or wrong base URL)", self.name, status
            )
        if status in (408, 409, 425) or status >= 500:
            return TransientError(f"{self.name} returned {status}", self.name, status)
        if status >= 400:
            return ProviderUnavailable(f"{self.name} refused the request ({status})", self.name, status)
        try:
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"].get("content")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return MalformedResponse(f"{self.name} returned no completion", self.name, status)
        if content is None:
            content = ""
        if not isinstance(content, str):
            return MalformedResponse(f"{self.name} returned non-text content", self.name, status)
        usage = data.get("usage") or {}
        return Completion(
            text=content,
            provider=self.name,
            model=str(data.get("model") or self.model),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=round(latency_ms, 3),
            attempts=attempts,
            finish_reason=choice.get("finish_reason"),
        )

    def close(self) -> None:
        self._client.close()


class MockProvider:
    """Deterministic offline provider for development and tests. Never evaluative.

    With `script`, returns the scripted texts in order (the last repeats). Without,
    it answers from the evidence in the prompt: the first sentence of the first
    evidence line, as `ANSWER: ...` when the prompt asks for that form.
    """

    EVALUATIVE = False
    EVIDENCE = re.compile(r"^\[\d+\] \([^)]+\) (.*?)(?: Links: .*)?$", re.MULTILINE)

    def __init__(
        self,
        script: Optional[Sequence[str]] = None,
        model: str = "mock-1",
        meter: Optional[UsageMeter] = None,
        latency_s: float = 0.0,
    ):
        self.name, self.model = "mock", model
        self.latency_s = latency_s  # LLM_MOCK_LATENCY_MS: wait like a hosted model, for load tests
        self.script = list(script) if script is not None else None
        self.calls = 0
        self.prompts: List[str] = []
        self.meter = meter or USAGE

    def describe(self) -> Dict[str, Any]:
        return {"provider": "mock", "model": self.model, "evaluative": False}

    def health(self) -> Dict[str, Any]:
        return {"provider": "mock", "model": self.model, "ok": True}

    def generate(self, prompt: str) -> Completion:
        self.prompts.append(prompt)
        if self.latency_s > 0:
            time.sleep(self.latency_s)
        if self.script is not None:
            text = self.script[min(self.calls, len(self.script) - 1)] if self.script else ""
        else:
            match = self.EVIDENCE.search(prompt)
            sentence = re.split(r"(?<=[.!?])\s", match.group(1))[0] if match else "INSUFFICIENT EVIDENCE"
            text = f"ANSWER: {sentence}" if "reply ANSWER:" in prompt else sentence
        self.calls += 1
        out = Completion(text, "mock", self.model, max(1, len(prompt) // 4), max(1, len(text) // 4), 0.0)
        self.meter.success(out)
        return out


class FallbackProvider:
    """Try providers in order; move on only for errors another provider can fix."""

    def __init__(self, providers: Sequence[Any]):
        if not providers:
            raise ProviderUnavailable("no provider configured")
        self.providers = list(providers)
        self.name = self.providers[0].name
        self.model = self.providers[0].model

    def describe(self) -> Dict[str, Any]:
        return {**self.providers[0].describe(), "fallbacks": [p.describe() for p in self.providers[1:]]}

    def health(self) -> Dict[str, Any]:
        checks = [p.health() for p in self.providers]
        return {**checks[0], "ok": any(c["ok"] for c in checks), "fallbacks": checks[1:]}

    def generate(self, prompt: str) -> Completion:
        failed: List[str] = []
        for index, provider in enumerate(self.providers):
            try:
                completion = provider.generate(prompt)
            except FALLBACK_ON as exc:
                failed.append(f"{provider.name}/{provider.model}: {exc.kind}")
                if index == len(self.providers) - 1:
                    raise
                continue
            completion.fallback_from = failed
            return completion
        raise ProviderUnavailable("no provider answered")  # pragma: no cover


# ================================ Factory ===================================


def build(
    name: str,
    model: str = "",
    base_url: str = "",
    temperature: float = 0.0,
    max_tokens: int = 512,
    reasoning_effort: Optional[str] = None,
    timeout_s: float = 60.0,
    max_retries: int = 2,
    max_rate_limit_wait_s: float = 90.0,
    key_env: str = "",
    transport: Optional[httpx.BaseTransport] = None,
    mock_latency_s: float = 0.0,
) -> Any:
    if name == "mock":
        return MockProvider(model=model or "mock-1", latency_s=mock_latency_s)
    if name not in PRODUCT_PROVIDERS:
        raise ProviderUnavailable(
            f"provider {name!r} is available on the research route only; the product path supports {PRODUCT_PROVIDERS}",
            name,
        )
    env = key_env or KEY_ENV.get(name, "")
    key = resolve_key(env) if env else None
    if name in KEY_ENV and not key:
        raise ProviderUnavailable(f"{env} is not set in the environment or .env", name)
    return ChatProvider(
        name,
        model or DEFAULT_MODELS.get(name, ""),
        base_url or None,
        key,
        temperature,
        max_tokens,
        reasoning_effort,
        timeout_s,
        max_retries,
        max_rate_limit_wait_s,
        transport=transport,
    )


def from_settings(settings: Any, transport: Optional[httpx.BaseTransport] = None) -> Any:
    """The configured provider, wrapped in a fallback chain when LLM_FALLBACK_PROVIDER is set."""
    common = dict(
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        reasoning_effort=settings.llm_reasoning_effort,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        max_rate_limit_wait_s=settings.llm_rate_limit_max_wait_s,
        transport=transport,
    )
    primary = build(
        settings.llm_provider,
        settings.llm_model,
        settings.llm_base_url,
        mock_latency_s=getattr(settings, "llm_mock_latency_ms", 0) / 1000,
        **common,
    )
    if not settings.llm_fallback_provider:
        return primary
    fallback = build(
        settings.llm_fallback_provider,
        settings.llm_fallback_model or settings.llm_model,
        settings.llm_fallback_base_url,
        key_env=settings.llm_fallback_key_env,
        **common,
    )
    return FallbackProvider([primary, fallback])
