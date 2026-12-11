from typing import List
from openai import AsyncOpenAI
from app.config import settings

client = AsyncOpenAI(
    api_key=settings.openai_api_key,
    base_url=settings.openai_base_url,
)

async def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []

    response = await client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    return [item.embedding for item in response.data]

async def generate_answer(system_prompt: str, user_prompt: str) -> str:
    response = await client.chat.completions.create(
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content or ""