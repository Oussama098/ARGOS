import os
import logging
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)


class GroqClient:
    """Groq client compatible with the agents' generate() interface."""

    def __init__(self) -> None:
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is not set"
            )

        self.model = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-120b",
        )

        base_url = os.getenv(
            "GROQ_BASE_URL",
            "https://api.groq.com/openai/v1",
        )

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=90.0,
            max_retries=2,
        )

    def _extract_content(self, response: Any) -> str:
        if not response.choices:
            raise RuntimeError("Groq returned no choices")

        message = response.choices[0].message
        content = getattr(message, "content", None)

        if isinstance(content, str) and content.strip():
            return content.strip()

        for attr in ("reasoning_content", "reasoning"):
            value = getattr(message, attr, None)
            if isinstance(value, str) and value.strip():
                logger.warning(
                    "Groq returned empty content; using %s fallback text",
                    attr,
                )
                return value.strip()

        raise RuntimeError("Groq returned an empty response")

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
            int(os.getenv("GROQ_MAX_TOKENS", "2000")),
        )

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
            return self._extract_content(response)
        except Exception:
            logger.exception("Groq request failed: model=%s", self.model)
            raise

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            **kwargs,
        )
        return self._extract_content(response)

    def query(self, prompt: str, **kwargs: Any) -> str:
        return self.generate(
            system_prompt="You are a helpful tutor.",
            user_prompt=prompt,
            **kwargs,
        )
