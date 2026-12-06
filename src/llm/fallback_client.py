"""LLM client with automatic provider fallback.

The agents only depend on ``generate(system_prompt, user_prompt)``. This
client tries the configured providers in order and switches to the next one
when a call fails (credits exhausted 402, rate limit 429, timeout, network
error, empty answer, ...).

A provider that has just failed is put in "cooldown" for a short period:
the next calls go directly to the following provider instead of paying the
latency of a call that is very likely to fail again.

Configuration (environment variables):

    LLM_PROVIDERS                 ordered list, default "groq,openrouter"
    LLM_PROVIDER_COOLDOWN_SECONDS default 120

A provider whose credentials are missing is skipped at start-up.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

DEFAULT_PROVIDERS = "groq,openrouter"
DEFAULT_COOLDOWN_SECONDS = 120


class AllProvidersFailedError(RuntimeError):
    """Every configured LLM provider failed for this request."""


def _short_error(exc: Exception) -> str:
    """One-line description of a provider error (no huge payloads in logs)."""
    status = getattr(exc, "status_code", None)
    text = str(exc).replace("\n", " ")
    labels = {402: "credits exhausted", 429: "rate limited",
              401: "invalid API key", 403: "forbidden"}
    if status in labels:
        return f"HTTP {status} ({labels[status]})"
    if status:
        return f"HTTP {status}: {text[:120]}"
    return f"{type(exc).__name__}: {text[:120]}"


class FallbackLLMClient:

    def __init__(self, providers: list[tuple[str, Any]],
                 cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if not providers:
            raise ValueError("At least one LLM provider is required.")
        self.providers = providers
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._unavailable_until: dict[str, float] = {}
        self._last_error: dict[str, str] = {}
        self._lock = threading.Lock()
        self.last_provider: str | None = None
        self.calls: dict[str, int] = {name: 0 for name, _ in providers}
        self.failures: dict[str, int] = {name: 0 for name, _ in providers}

    @property
    def model(self) -> str:
        """Model of the provider used last (or of the first provider)."""
        name = self.last_provider or self.providers[0][0]
        client = dict(self.providers)[name]
        return f"{name}:{getattr(client, 'model', '?')}"

    def _ordered_providers(self) -> list[tuple[str, Any]]:
        """Available providers first; providers in cooldown at the end."""
        now = self._clock()
        with self._lock:
            ready = [p for p in self.providers
                     if self._unavailable_until.get(p[0], 0) <= now]
            cooling = [p for p in self.providers if p not in ready]
        return ready + cooling

    def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        errors = []
        for name, client in self._ordered_providers():
            try:
                with self._lock:
                    self.calls[name] += 1
                response = client.generate(system_prompt, user_prompt, **kwargs)
                if not response or not str(response).strip():
                    raise RuntimeError("empty response")
                with self._lock:
                    self._unavailable_until.pop(name, None)
                    self.last_provider = name
                if errors:
                    logger.warning("[LLM] fallback succeeded with %s after: %s",
                                   name, "; ".join(errors))
                return response
            except Exception as exc:  # any provider failure -> next provider
                reason = _short_error(exc)
                errors.append(f"{name}: {reason}")
                with self._lock:
                    self.failures[name] += 1
                    self._last_error[name] = reason
                    self._unavailable_until[name] = (
                        self._clock() + self.cooldown_seconds)
                logger.warning("[LLM] provider %s failed (%s); trying next provider.",
                               name, reason)

        raise AllProvidersFailedError(
            "All LLM providers failed: " + "; ".join(errors))

    def status(self) -> dict:
        """Provider status, exposed by GET /health."""
        now = self._clock()
        with self._lock:
            return {
                "order": [name for name, _ in self.providers],
                "last_provider": self.last_provider,
                "providers": {
                    name: {
                        "model": getattr(client, "model", None),
                        "available": self._unavailable_until.get(name, 0) <= now,
                        "cooldown_remaining_s": max(
                            0, round(self._unavailable_until.get(name, 0) - now)),
                        "calls": self.calls[name],
                        "failures": self.failures[name],
                        "last_error": self._last_error.get(name),
                    }
                    for name, client in self.providers
                },
            }


def _make_provider(name: str):
    name = name.strip().lower()
    if name == "groq":
        if not os.getenv("GROQ_API_KEY"):
            return None
        from llm.groq_client import GroqClient
        return GroqClient()
    if name == "openrouter":
        if not os.getenv("OPENROUTER_API_KEY"):
            return None
        from llm.openrouter_client import OpenRouterClient
        return OpenRouterClient()
    if name == "nim":
        if not (os.getenv("NVIDIA_API_KEY") and os.getenv("NVIDIA_NIM_MODEL")):
            return None
        from llm.nim_client import NIMClient
        return NIMClient()
    raise ValueError(f"Unknown LLM provider: {name!r}")


def build_llm_client() -> FallbackLLMClient:
    """Build the LLM client of the API from the environment."""
    names = [n for n in os.getenv("LLM_PROVIDERS", DEFAULT_PROVIDERS).split(",")
             if n.strip()]
    providers = []
    for name in names:
        client = _make_provider(name)
        if client is None:
            logger.warning("[LLM] provider %s skipped: credentials missing.", name)
            continue
        providers.append((name.strip().lower(), client))

    try:
        cooldown = float(os.getenv("LLM_PROVIDER_COOLDOWN_SECONDS",
                                   DEFAULT_COOLDOWN_SECONDS))
    except ValueError:
        cooldown = DEFAULT_COOLDOWN_SECONDS

    if not providers:
        raise ValueError("No LLM provider is configured (check LLM_PROVIDERS "
                         "and the API keys in .env).")
    return FallbackLLMClient(providers, cooldown_seconds=cooldown)
