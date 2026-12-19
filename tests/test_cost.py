"""Stage 15 step 3: token budgets per question and the cost estimate on each answer."""

import dataclasses

import pytest

from app import config
from app.reasoning import answers
from tests.test_answers import PROCEDURE_Q, ask
from tests.test_checks_kb import kb  # noqa: F401  (fixture)


def with_prices(monkeypatch, inp, out):
    settings = dataclasses.replace(config.get_settings(), llm_price_input_per_mtok=inp, llm_price_output_per_mtok=out)
    monkeypatch.setattr(answers, "get_settings", lambda: settings)


def test_cost_is_estimated_from_the_configured_prices(kb, monkeypatch):  # noqa: F811
    svc, kb_id, _ = kb
    with_prices(monkeypatch, 0.15, 0.60)
    out, _, _ = ask(svc, kb_id, ["ANSWER: MP-101 applies to the TX-440 traction inverter."])
    u = out["usage"]
    assert u["input_tokens"] > 0 and u["cost_usd"] == round(
        (u["input_tokens"] * 0.15 + u["output_tokens"] * 0.6) / 1e6, 6
    )


def test_no_price_means_no_cost_claim(kb, monkeypatch):  # noqa: F811
    svc, kb_id, _ = kb
    with_prices(monkeypatch, 0.0, 0.0)
    out, _, _ = ask(svc, kb_id, ["ANSWER: MP-101 applies to the TX-440 traction inverter."])
    assert out["usage"]["cost_usd"] is None


def test_input_budget_stops_the_call_and_abstains(kb):  # noqa: F811
    svc, kb_id, _ = kb
    out, provider, _ = ask(svc, kb_id, ["ANSWER: MP-101 applies."], max_input_tokens=50)
    assert provider.calls == 0 and out["status"] == "abstained"
    assert out["loop"]["stop_reason"] == "input_token_budget_exhausted"


def test_budgets_come_from_settings():
    s = dataclasses.replace(config.get_settings(), question_max_input_tokens=1234, question_max_output_tokens=56)
    req = answers.request_from_settings(s, question=PROCEDURE_Q, kb_id="k")
    assert (req.max_input_tokens, req.max_output_tokens) == (1234, 56)


@pytest.mark.parametrize(
    "env, fragment",
    [
        ({"QUESTION_MAX_INPUT_TOKENS": "0"}, "QUESTION_MAX_INPUT_TOKENS must be positive"),
        ({"LLM_PRICE_OUTPUT_PER_MTOK": "-1"}, "must be >= 0"),
        ({"LLM_MOCK_LATENCY_MS": "-5"}, "LLM_MOCK_LATENCY_MS must be >= 0"),
    ],
)
def test_invalid_cost_settings_are_rejected(env, fragment):
    with pytest.raises(config.SettingsError, match=fragment):
        config.load_settings({"APP_ENV": "test", **env})


def test_mock_latency_setting_makes_the_mock_wait():
    import time

    from app.llm import providers

    s = config.load_settings({"APP_ENV": "test", "LLM_PROVIDER": "mock", "LLM_MOCK_LATENCY_MS": "120"})
    mock = providers.from_settings(s)
    assert isinstance(mock, providers.MockProvider) and mock.latency_s == pytest.approx(0.12)
    t = time.perf_counter()
    mock.generate("Question: x")
    assert time.perf_counter() - t >= 0.1
    assert providers.from_settings(config.load_settings({"APP_ENV": "test", "LLM_PROVIDER": "mock"})).latency_s == 0
