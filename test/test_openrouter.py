import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)

response = client.chat.completions.create(
    model=os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b"),
    messages=[
        {"role": "user", "content": "Reply with the word OK."}
    ],
)

print(response.choices[0].message.content)