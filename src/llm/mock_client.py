from pathlib import Path
import sys
sys.path.append(
    str(Path(__file__).resolve().parent.parent / "src")
)
from llm.base import LLMClient


class MockLLMClient(LLMClient):

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        return (
            "Mock LLM response.\n\n"
            f"System prompt length: {len(system_prompt)}\n"
            f"User prompt length: {len(user_prompt)}"
        )