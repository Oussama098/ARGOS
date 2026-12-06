
import os
import logging
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)


class OpenRouterClient:
    """OpenRouter client compatible with the agents' generate() interface."""

    def __init__(self) -> None:
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY environment variable is not set"
            )

        self.model = os.getenv(
            "OPENROUTER_MODEL",
        )

        self.fallback_model = os.getenv(
            "OPENROUTER_FALLBACK_MODEL",
        )

        base_url = os.getenv(
            "OPENROUTER_BASE_URL",
        )

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=90.0,
            max_retries=2,
        )

    def _extract_content(self, response: Any) -> str:
        if not response.choices:
            raise RuntimeError("OpenRouter returned no choices")

        message = response.choices[0].message
        content = getattr(message, "content", None)

        if isinstance(content, str) and content.strip():
            return content.strip()

        # Some reasoning models may place text in reasoning fields when
        # content is empty; use it only as a last resort.
        for attr in ("reasoning_content", "reasoning"):
            value = getattr(message, attr, None)
            if isinstance(value, str) and value.strip():
                logger.warning(
                    "OpenRouter returned empty content; using %s fallback text",
                    attr,
                )
                return value.strip()

        raise RuntimeError("OpenRouter returned an empty response")

    def _should_use_fallback_model(self, exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        message = str(exc).lower()
        retryable_status = status_code in {402, 408, 409, 429, 500, 502, 503, 504}
        return (
            bool(self.fallback_model)
            and self.fallback_model != self.model
            and (
                retryable_status
                or "empty response" in message
            )
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        **kwargs: Any,
    ) -> str:
        """Generate a response using the interface expected by the agents."""

        temperature = kwargs.pop("temperature", 0.2)
        max_tokens = kwargs.pop(
            "max_tokens",
            int(os.getenv("OPENROUTER_MAX_TOKENS", "2000")),
        )

        # Only request JSON when the caller explicitly requires it.
        response_format = kwargs.pop("response_format", None)

        request = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }

        if response_format is not None:
            request["response_format"] = response_format

        try:
            response = self.client.chat.completions.create(**request)
            content = self._extract_content(response)
            return content

        except Exception as exc:
            if not self._should_use_fallback_model(exc):
                logger.exception(
                    "OpenRouter request failed: model=%s",
                    self.model,
                )
                raise

            logger.warning(
                "OpenRouter primary model failed (%s: %s); "
                "retrying with fallback model=%s",
                type(exc).__name__,
                exc,
                self.fallback_model,
            )

            request["model"] = self.fallback_model

            try:
                response = self.client.chat.completions.create(**request)
                content = self._extract_content(response)
            except Exception:
                logger.exception(
                    "OpenRouter fallback request failed: model=%s",
                    self.fallback_model,
                )
                raise

            self.model = self.fallback_model
            return content

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Optional compatibility method for callers using chat()."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            **kwargs,
        )

        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("OpenRouter returned an empty response")

        return response.choices[0].message.content.strip()

    def query(self, prompt: str, **kwargs: Any) -> str:
        """Optional compatibility method for callers using query()."""

        return self.generate(
            system_prompt="You are a helpful tutor.",
            user_prompt=prompt,
            **kwargs,
        )
