import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parent.parent / "src")
)

import os

from dotenv import load_dotenv
from openai import OpenAI

from llm.base import LLMClient

load_dotenv()


class NIMClient(LLMClient):

    def __init__(
        self,
        model=None,
        base_url=None
    ):
        api_key = os.getenv("NVIDIA_API_KEY")

        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY environment variable is not set."
            )

        self.model = model or os.getenv(
            "NVIDIA_NIM_MODEL"
        )

        self.base_url = base_url or os.getenv(
            "NVIDIA_NIM_BASE_URL"
        )

        self.client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=90.0,
            max_retries=1
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        **kwargs
    ) -> str:

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=kwargs.get("temperature", 0.2),
            max_tokens=kwargs.get("max_tokens", 2000)
        )

        if not response.choices:
            raise RuntimeError(
                "NVIDIA NIM returned no choices.\n"
                f"Response: {response}"
            )

        choice = response.choices[0]

        content = choice.message.content

        if not content:
            raise RuntimeError(
                "NVIDIA NIM returned an empty response.\n"
                f"Finish reason: {choice.finish_reason}\n"
                f"Message: {choice.message}\n"
                f"Full response: {response}"
            )

        return content