
import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

client = OpenAI(
    api_key=os.getenv("NVIDIA_API_KEY"),
    base_url="https://integrate.api.nvidia.com/v1",
    timeout=90.0,
    max_retries=0,
)

model = "deepseek-ai/deepseek-v4.1-flash"

print("Testing streaming:", model)
start = time.time()

try:
    with client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "Reply with exactly: NIM_OK"}
        ],
        max_tokens=20,
        temperature=0,
        stream=True,
    ) as stream:
        for chunk in stream:
            if chunk.choices:
                content = chunk.choices[0].delta.content
                if content:
                    print(content, end="", flush=True)

    print("\nElapsed:", round(time.time() - start, 2), "seconds")

except Exception as exc:
    print("\nElapsed:", round(time.time() - start, 2), "seconds")
    print("ERROR:", type(exc).__name__, str(exc))
