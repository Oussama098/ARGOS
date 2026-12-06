"""Automatic LLM provider fallback (no network access)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm.fallback_client import (  # noqa: E402
    AllProvidersFailedError,
    FallbackLLMClient,
    build_llm_client,
)


class HTTPError(Exception):
    def __init__(self, status_code):
        super().__init__(f"Error code: {status_code} - {{huge payload}}")
        self.status_code = status_code


class Provider:
    def __init__(self, model, fail_with=None, answer="ok"):
        self.model = model
        self.fail_with = fail_with
        self.answer = answer
        self.calls = 0

    def generate(self, system_prompt, user_prompt, **kwargs):
        self.calls += 1
        if self.fail_with is not None:
            raise self.fail_with
        return self.answer


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_first_provider_is_used_when_it_works():
    a, b = Provider("A"), Provider("B")
    client = FallbackLLMClient([("openrouter", a), ("nim", b)])

    assert client.generate("s", "u") == "ok"
    assert (a.calls, b.calls) == (1, 0)
    assert client.last_provider == "openrouter"


@pytest.mark.parametrize("status", [402, 429, 500])
def test_falls_back_to_next_provider_on_http_error(status):
    a = Provider("A", fail_with=HTTPError(status))
    b = Provider("B", answer="from nim")
    client = FallbackLLMClient([("openrouter", a), ("nim", b)])

    assert client.generate("s", "u") == "from nim"
    assert client.last_provider == "nim"
    assert f"HTTP {status}" in client.status()["providers"]["openrouter"]["last_error"]


def test_empty_answer_triggers_fallback():
    client = FallbackLLMClient([("openrouter", Provider("A", answer="  ")),
                                ("nim", Provider("B", answer="ok"))])
    assert client.generate("s", "u") == "ok"


def test_failed_provider_is_skipped_during_cooldown_then_retried():
    clock = Clock()
    a = Provider("A", fail_with=HTTPError(402))
    b = Provider("B")
    client = FallbackLLMClient([("openrouter", a), ("nim", b)],
                               cooldown_seconds=120, clock=clock)

    client.generate("s", "u")                   # A fails, B answers
    client.generate("s", "u")                   # A in cooldown: B first
    assert (a.calls, b.calls) == (1, 2)
    assert client.status()["providers"]["openrouter"]["available"] is False

    clock.now += 121                            # cooldown expired
    a.fail_with = None                          # credits added again
    client.generate("s", "u")
    assert a.calls == 2
    assert client.last_provider == "openrouter"


def test_all_providers_failing_raises_short_error():
    client = FallbackLLMClient([("openrouter", Provider("A", fail_with=HTTPError(402))),
                                ("nim", Provider("B", fail_with=HTTPError(429)))])
    with pytest.raises(AllProvidersFailedError) as exc:
        client.generate("s", "u")
    message = str(exc.value)
    assert "credits exhausted" in message and "rate limited" in message
    assert "huge payload" not in message


def test_kwargs_are_forwarded():
    seen = {}

    class Recorder(Provider):
        def generate(self, system_prompt, user_prompt, **kwargs):
            seen.update(kwargs)
            return "ok"

    FallbackLLMClient([("x", Recorder("R"))]).generate("s", "u", max_tokens=50)
    assert seen == {"max_tokens": 50}


def test_build_skips_providers_without_credentials(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "openrouter,nim")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    # Empty value: load_dotenv() (called by the clients) does not override it.
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    client = build_llm_client()
    assert client.status()["order"] == ["openrouter"]


def test_build_fails_without_any_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "nim")
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    with pytest.raises(ValueError):
        build_llm_client()
